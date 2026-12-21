//! Rust side of the C kernel boundary.
//!
//! The C kernels live in `kernels/` and are compiled by `build.rs`. Every
//! public function is a thin, length-checked wrapper around the C ABI, and
//! callers dispatch on [`has_kernel`] (runtime CPUID + type support) with the
//! pure Rust path as the fallback.

use std::sync::atomic::{AtomicBool, Ordering};

use engine_core::QuantType;

static FORCE_DISABLE: AtomicBool = AtomicBool::new(false);

/// Globally disable all C/AVX2/ASM kernels (used by `--no-c-kernels`).
pub fn set_c_kernels_disabled(disabled: bool) {
    FORCE_DISABLE.store(disabled, Ordering::Release);
}

/// True when C/AVX2/ASM kernels are both supported on this CPU and enabled
/// (not disabled via [`set_c_kernels_disabled`] or `LK_NO_C_KERNELS=1`).
pub fn c_kernels_enabled() -> bool {
    if FORCE_DISABLE.load(Ordering::Acquire) {
        return false;
    }
    static ENV_DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ENV_DISABLED.get_or_init(|| std::env::var_os("LK_NO_C_KERNELS").is_some()) {
        return false;
    }
    cpu_supported()
}

#[cfg(target_arch = "x86_64")]
extern "C" {
    fn lk_cpu_has_avx2() -> i32;
    fn lk_dot_f32_avx2(a: *const f32, b: *const f32, n: i32) -> f32;
    fn lk_gather_e4m3_rows(src: *const u8, ids: *const u32, n_rows: i32, cols: i32, dst: *mut f32);
    fn lk_f32_reduce_add_strided(
        dst: *mut f32,
        base: *const f32,
        worker_stride: usize,
        n_workers: i32,
        len: i32,
    );
    fn lk_gemv_q8_0(src: *const u8, x: *const f32, k: i32) -> f32;
    fn lk_gemv_q4_0(src: *const u8, x: *const f32, k: i32) -> f32;
    fn lk_gemv_q4_k(src: *const u8, x: *const f32, k: i32) -> f32;
    fn lk_gemv_q5_k(src: *const u8, x: *const f32, k: i32) -> f32;
    fn lk_gemv_q6_k(src: *const u8, x: *const f32, k: i32) -> f32;
    fn lk_gemv_nvfp4(src: *const u8, x: *const f32, k: i32) -> f32;
    fn lk_gemv_mxfp4(src: *const u8, x: *const f32, k: i32) -> f32;
    fn lk_gemv_iq4_nl(src: *const u8, x: *const f32, k: i32) -> f32;
    fn lk_mxfp4_gate_up_rows(
        gate: *const u8,
        up: *const u8,
        limit: f32,
        x_mat: *const f32,
        m: i32,
        k: i32,
        n: i32,
        row_start: i32,
        row_end: i32,
        act_out: *mut f32,
    );
    fn lk_mxfp4_down_rows(
        down: *const u8,
        weights: *const f32,
        act_mat: *const f32,
        m: i32,
        n: i32,
        hidden: i32,
        row_start: i32,
        row_end: i32,
        tok_idx: *const i32,
        out_acc: *mut f32,
    );
    fn lk_stq_pair1_pre_quant(
        suh_f16: *const u8,
        x: *const f32,
        m: i32,
        k: i32,
        xq: *mut i16,
        xscale: *mut f64,
    );
    fn lk_stq_pair1_matvec_rows(
        trellis: *const u8,
        rate_idx: i32,
        xq: *const i16,
        xscale: *const f64,
        m: i32,
        k: i32,
        n: i32,
        nt_start: i32,
        nt_end: i32,
        out_acc: *mut f32,
    );
    fn lk_stq_pair1_matvec_rows_tile(
        trellis: *const u8,
        rate_idx: i32,
        xq: *const i16,
        xscale: *const f64,
        m: i32,
        k: i32,
        n: i32,
        nt_start: i32,
        nt_end: i32,
        out_acc: *mut f32,
        out_stride: i32,
        nt_out_base: i32,
    );
    fn lk_stq_pair1_post(svh_f16: *const u8, out: *mut f32, m: i32, n: i32);
    fn lk_stq_pair1_post_swiglu_pre_quant(
        svh_g: *const u8,
        svh_u: *const u8,
        suh_d: *const u8,
        g_row: *mut f32,
        u_row: *mut f32,
        n: i32,
        limit: f32,
        xq_d: *mut i16,
        xsc_d: *mut f64,
    );
    fn lk_stq_pair1_matvec(
        trellis: *const u8,
        rate_idx: i32,
        suh_f16: *const u8,
        svh_f16: *const u8,
        x: *const f32,
        m: i32,
        k: i32,
        n: i32,
        out: *mut f32,
    );
    fn lk_stq_pair1_expert(
        blob: *const u8,
        gu_rate: i32,
        up_rate: i32,
        d_rate: i32,
        x: *const f32,
        m: i32,
        n_embd: i32,
        n_ff: i32,
        limit: f32,
        out: *mut f32,
    );
    fn lk_nvfp4_gate_up_rows(
        gate: *const u8,
        up: *const u8,
        s_gate: f32,
        s_up: f32,
        limit: f32,
        x_mat: *const f32,
        m: i32,
        k: i32,
        n: i32,
        row_start: i32,
        row_end: i32,
        act_out: *mut f32,
    );
    fn lk_nvfp4_down_rows(
        down: *const u8,
        s_down: f32,
        weights: *const f32,
        act_mat: *const f32,
        m: i32,
        n: i32,
        hidden: i32,
        row_start: i32,
        row_end: i32,
        tok_idx: *const i32,
        out_acc: *mut f32,
    );
    fn lk_nvfp4_quant_act(src: *const f32, dst_bytes: *mut u8, len: i32);
    fn lk_nvfp4_quant_act_f16(src_f16: *const u16, dst_bytes: *mut u8, len: i32);
    fn lk_f32_to_f16_row(src: *const f32, dst_f16: *mut u16, len: i32);
    fn lk_f16_to_f32_row(src_f16: *const u16, dst: *mut f32, len: i32);
    fn lk_nvfp4_gate_up_rows_q8(
        gate: *const u8,
        up: *const u8,
        s_gate: f32,
        s_up: f32,
        limit: f32,
        x_q8_ptrs: *const *const u8,
        m: i32,
        k: i32,
        n: i32,
        row_start: i32,
        row_end: i32,
        act_out: *mut f32,
        act_q8_out: *mut u8,
    );
    fn lk_nvfp4_down_rows_q8(
        down: *const u8,
        s_down: f32,
        weights: *const f32,
        act_q8: *const u8,
        m: i32,
        n: i32,
        hidden: i32,
        row_start: i32,
        row_end: i32,
        tok_idx: *const i32,
        out_acc: *mut f32,
    );
}

#[cfg(target_arch = "x86_64")]
pub fn cpu_supported() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| unsafe { lk_cpu_has_avx2() != 0 })
}

#[cfg(not(target_arch = "x86_64"))]
pub fn cpu_supported() -> bool {
    false
}

/// True when a C/AVX2/ASM kernel exists for `dtype` on this CPU and is enabled.
pub fn has_kernel(dtype: QuantType) -> bool {
    c_kernels_enabled()
        && matches!(
            dtype,
            QuantType::Q8_0
                | QuantType::Q4_0
                | QuantType::Q4K
                | QuantType::Q5K
                | QuantType::Q6K
                | QuantType::Nvfp4
                | QuantType::Mxfp4
                | QuantType::Iq4Nl
        )
}

/// FP32 dot product via x86_64 AVX2+FMA 4-accumulator inline assembly.
///
/// # Safety
/// Caller must ensure `c_kernels_enabled()` (AVX2+FMA available).
#[cfg(target_arch = "x86_64")]
pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    lk_dot_f32_avx2(a.as_ptr(), b.as_ptr(), n as i32)
}

/// Single-threaded OCP E4M3 -> FP32 table row gather with software prefetching.
///
/// # Safety
/// Every `id` in `ids` must satisfy `(id as usize + 1) * cols <= src.len()`,
/// `dst.len() >= ids.len() * cols`, and `c_kernels_enabled()` must hold.
#[cfg(target_arch = "x86_64")]
pub unsafe fn gather_e4m3_rows(src: &[u8], ids: &[u32], cols: usize, dst: &mut [f32]) {
    debug_assert!(dst.len() >= ids.len() * cols);
    lk_gather_e4m3_rows(
        src.as_ptr(),
        ids.as_ptr(),
        ids.len() as i32,
        cols as i32,
        dst.as_mut_ptr(),
    );
}

/// AVX2 4-way unrolled strided reduction across `n_workers` buffers into `dst`.
///
/// # Safety
/// `dst` must hold `len` floats, `base` must hold
/// `(n_workers - 1) * worker_stride + len` floats, and `c_kernels_enabled()` must hold.
#[cfg(target_arch = "x86_64")]
pub unsafe fn f32_reduce_add_strided(
    dst: *mut f32,
    base: *const f32,
    worker_stride: usize,
    n_workers: usize,
    len: usize,
) {
    lk_f32_reduce_add_strided(dst, base, worker_stride, n_workers as i32, len as i32);
}

/// Dispatch table exposed for the benchmark tool.
pub const KERNEL_TYPES: &[QuantType] = &[
    QuantType::Q8_0,
    QuantType::Q4_0,
    QuantType::Q4K,
    QuantType::Q5K,
    QuantType::Q6K,
    QuantType::Nvfp4,
    QuantType::Mxfp4,
    QuantType::Iq4Nl,
];

#[inline]
fn check(src: &[u8], x: &[f32], bpb: usize) -> (usize, usize) {
    let k = x.len();
    assert_eq!(k % 32, 0, "row length must be a multiple of 32");
    assert_eq!(src.len(), k / 32 * bpb, "packed row has the wrong size");
    (k, k / 32)
}

/// # Safety
/// `src` must hold one packed Q8_0 row of `x.len()` weights.
pub unsafe fn gemv_q8_0_avx2(src: &[u8], x: &[f32]) -> f32 {
    let (k, _) = check(src, x, 34);
    #[cfg(target_arch = "x86_64")]
    {
        lk_gemv_q8_0(src.as_ptr(), x.as_ptr(), k as i32)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, x, k);
        unreachable!("x86_64 C kernel called on non-x86_64")
    }
}

/// # Safety
/// `src` must hold one packed Q4_0 row of `x.len()` weights.
pub unsafe fn gemv_q4_0_avx2(src: &[u8], x: &[f32]) -> f32 {
    let (k, _) = check(src, x, 18);
    #[cfg(target_arch = "x86_64")]
    {
        lk_gemv_q4_0(src.as_ptr(), x.as_ptr(), k as i32)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, x, k);
        unreachable!("x86_64 C kernel called on non-x86_64")
    }
}

/// # Safety
/// `src` must hold one packed Q4_K row of `x.len()` weights.
pub unsafe fn gemv_q4_k_avx2(src: &[u8], x: &[f32]) -> f32 {
    let (k, _) = check(src, x, 18); // 144 bytes per 256 weights = 18 per 32
    assert_eq!(src.len(), k / 256 * 144);
    #[cfg(target_arch = "x86_64")]
    {
        lk_gemv_q4_k(src.as_ptr(), x.as_ptr(), k as i32)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, x, k);
        unreachable!("x86_64 C kernel called on non-x86_64")
    }
}

/// # Safety
/// `src` must hold one packed Q5_K row of `x.len()` weights (`x.len()` multiple of 256).
pub unsafe fn gemv_q5_k_avx2(src: &[u8], x: &[f32]) -> f32 {
    let k = x.len();
    assert_eq!(k % 256, 0, "Q5_K row length must be a multiple of 256");
    assert_eq!(src.len(), k / 256 * 176, "Q5_K packed row has wrong size");
    #[cfg(target_arch = "x86_64")]
    {
        lk_gemv_q5_k(src.as_ptr(), x.as_ptr(), k as i32)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, x, k);
        unreachable!("x86_64 C kernel called on non-x86_64")
    }
}

/// # Safety
/// `src` must hold one packed Q6_K row of `x.len()` weights (`x.len()` multiple of 256).
pub unsafe fn gemv_q6_k_avx2(src: &[u8], x: &[f32]) -> f32 {
    let k = x.len();
    assert_eq!(k % 256, 0, "Q6_K row length must be a multiple of 256");
    assert_eq!(src.len(), k / 256 * 210, "Q6_K packed row has wrong size");
    #[cfg(target_arch = "x86_64")]
    {
        lk_gemv_q6_k(src.as_ptr(), x.as_ptr(), k as i32)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, x, k);
        unreachable!("x86_64 C kernel called on non-x86_64")
    }
}

/// # Safety
/// `src` must hold one packed MXFP4 row of `x.len()` weights.
pub unsafe fn gemv_mxfp4_avx2(src: &[u8], x: &[f32]) -> f32 {
    let (k, _) = check(src, x, 17);
    #[cfg(target_arch = "x86_64")]
    {
        lk_gemv_mxfp4(src.as_ptr(), x.as_ptr(), k as i32)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, x, k);
        unreachable!("x86_64 C kernel called on non-x86_64")
    }
}

/// # Safety
/// `src` must hold one packed IQ4_NL row of `x.len()` weights.
pub unsafe fn gemv_iq4_nl_avx2(src: &[u8], x: &[f32]) -> f32 {
    let (k, _) = check(src, x, 18);
    #[cfg(target_arch = "x86_64")]
    {
        lk_gemv_iq4_nl(src.as_ptr(), x.as_ptr(), k as i32)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, x, k);
        unreachable!("x86_64 C kernel called on non-x86_64")
    }
}

/// Batched MXFP4 gate+up+SwiGLU over row range `[row_start..row_end)` for `m` tokens.
///
/// # Safety
/// Pointers must be valid for the given shapes and AVX2+FMA must be available.
#[allow(clippy::too_many_arguments)]
pub unsafe fn mxfp4_gate_up_rows(
    gate: *const u8,
    up: *const u8,
    limit: f32,
    x_mat: *const f32,
    m: usize,
    k: usize,
    n: usize,
    row_start: usize,
    row_end: usize,
    act_out: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_mxfp4_gate_up_rows(
            gate,
            up,
            limit,
            x_mat,
            m as i32,
            k as i32,
            n as i32,
            row_start as i32,
            row_end as i32,
            act_out,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (gate, up, limit, x_mat, m, k, n, row_start, row_end, act_out);
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Batched MXFP4 down projection + weighted accumulation over `[row_start..row_end)`.
///
/// # Safety
/// Pointers must be valid for the given shapes and AVX2+FMA must be available.
#[allow(clippy::too_many_arguments)]
pub unsafe fn mxfp4_down_rows(
    down: *const u8,
    weights: *const f32,
    act_mat: *const f32,
    m: usize,
    n: usize,
    hidden: usize,
    row_start: usize,
    row_end: usize,
    tok_idx: *const i32,
    out_acc: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_mxfp4_down_rows(
            down,
            weights,
            act_mat,
            m as i32,
            n as i32,
            hidden as i32,
            row_start as i32,
            row_end as i32,
            tok_idx,
            out_acc,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            down, weights, act_mat, m, n, hidden, row_start, row_end, tok_idx, out_acc,
        );
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// STQ-Trellis `PAIR1` (`pair1-w16-v1`) AVX2 `q15` matrix-vector multiply.
///
/// # Safety
/// Buffers must match `(m, k, n)` and `rate_idx` must be in `0..=20`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn stq_pair1_matvec_avx2(
    trellis: &[u8],
    rate_idx: u8,
    suh_f16: &[u8],
    svh_f16: &[u8],
    x: &[f32],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    assert!(rate_idx <= 20 && k.is_multiple_of(128) && n.is_multiple_of(128));
    let min_trellis = (n / 16) * (k / 16) * (2 * (24 + 2 * rate_idx as usize));
    assert!(trellis.len() >= min_trellis);
    assert!(suh_f16.len() >= 2 * k && svh_f16.len() >= 2 * n);
    assert!(x.len() >= m * k && out.len() >= m * n);
    #[cfg(target_arch = "x86_64")]
    {
        lk_stq_pair1_matvec(
            trellis.as_ptr(),
            rate_idx as i32,
            suh_f16.as_ptr(),
            svh_f16.as_ptr(),
            x.as_ptr(),
            m as i32,
            k as i32,
            n as i32,
            out.as_mut_ptr(),
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (trellis, rate_idx, suh_f16, svh_f16, x, m, k, n, out);
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Full v8 `PAIR1` SwiGLU expert evaluation using AVX2 `q15` integer accumulation.
///
/// # Safety
/// `blob` must hold a valid v8 `PAIR1` expert blob for `(n_embd, n_ff, gu_rate, up_rate, d_rate)`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn stq_pair1_expert_avx2(
    blob: &[u8],
    gu_rate: u8,
    up_rate: u8,
    d_rate: u8,
    x: &[f32],
    m: usize,
    n_embd: usize,
    n_ff: usize,
    limit: f32,
    out: &mut [f32],
) {
    assert!(gu_rate <= 20 && up_rate <= 20 && d_rate <= 20);
    assert!(n_embd.is_multiple_of(128) && n_ff.is_multiple_of(128));
    let tb = |r: usize, c: usize, ri: u8| (r / 16) * (c / 16) * (2 * (24 + 2 * ri as usize));
    let min_blob = tb(n_ff, n_embd, gu_rate)
        + tb(n_ff, n_embd, up_rate)
        + tb(n_embd, n_ff, d_rate)
        + 6 * (n_embd + n_ff);
    assert!(blob.len() >= min_blob);
    assert!(x.len() >= m * n_embd && out.len() >= m * n_embd);
    #[cfg(target_arch = "x86_64")]
    {
        lk_stq_pair1_expert(
            blob.as_ptr(),
            gu_rate as i32,
            up_rate as i32,
            d_rate as i32,
            x.as_ptr(),
            m as i32,
            n_embd as i32,
            n_ff as i32,
            limit,
            out.as_mut_ptr(),
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            blob, gu_rate, up_rate, d_rate, x, m, n_embd, n_ff, limit, out,
        );
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Pre-scale + Hadamard-128 + `int16` quantize rows for `stq_pair1_matvec_rows_avx2`.
///
/// # Safety
/// `suh_f16` has >= `2 * k` bytes, `x` >= `m * k`, `xq` >= `m * k`, `xscale` >= `m`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn stq_pair1_pre_quant_avx2(
    suh_f16: *const u8,
    x: *const f32,
    m: usize,
    k: usize,
    xq: *mut i16,
    xscale: *mut f64,
) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_stq_pair1_pre_quant(suh_f16, x, m as i32, k as i32, xq, xscale);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (suh_f16, x, m, k, xq, xscale);
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Compute output tile range `[nt_start..nt_end)` of an STQ PAIR1 matvec (thread-safe
/// across disjoint tile ranges for parallel row-striping across CPU cores).
///
/// # Safety
/// All pointers must remain valid across `[nt_start..nt_end)` and ranges across threads
/// must be disjoint on `out_acc`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn stq_pair1_matvec_rows_avx2(
    trellis: *const u8,
    rate_idx: u8,
    xq: *const i16,
    xscale: *const f64,
    m: usize,
    k: usize,
    n: usize,
    nt_start: usize,
    nt_end: usize,
    out_acc: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_stq_pair1_matvec_rows(
            trellis,
            rate_idx as i32,
            xq,
            xscale,
            m as i32,
            k as i32,
            n as i32,
            nt_start as i32,
            nt_end as i32,
            out_acc,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            trellis, rate_idx, xq, xscale, m, k, n, nt_start, nt_end, out_acc,
        );
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Like [`stq_pair1_matvec_rows_avx2`], writing tile `nt` at column `(nt - nt_out_base) * 16`
/// with row stride `out_stride` so workers can compute L1-local `[m, 128]` blocks.
///
/// # Safety
/// All pointers must remain valid across `[nt_start..nt_end)` and `out_acc` must hold
/// at least `m * out_stride` floats with `(nt_end - nt_out_base) * 16 <= out_stride`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn stq_pair1_matvec_rows_tile_avx2(
    trellis: *const u8,
    rate_idx: u8,
    xq: *const i16,
    xscale: *const f64,
    m: usize,
    k: usize,
    n: usize,
    nt_start: usize,
    nt_end: usize,
    out_acc: *mut f32,
    out_stride: usize,
    nt_out_base: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_stq_pair1_matvec_rows_tile(
            trellis,
            rate_idx as i32,
            xq,
            xscale,
            m as i32,
            k as i32,
            n as i32,
            nt_start as i32,
            nt_end as i32,
            out_acc,
            out_stride as i32,
            nt_out_base as i32,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            trellis,
            rate_idx,
            xq,
            xscale,
            m,
            k,
            n,
            nt_start,
            nt_end,
            out_acc,
            out_stride,
            nt_out_base,
        );
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Apply post-Hadamard-128 and `svh_f16` scaling in-place on `[m, n]`.
///
/// # Safety
/// `svh_f16` has >= `2 * n` bytes and `out` has >= `m * n` floats.
pub unsafe fn stq_pair1_post_avx2(svh_f16: *const u8, out: *mut f32, m: usize, n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_stq_pair1_post(svh_f16, out, m as i32, n as i32);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (svh_f16, out, m, n);
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Fused post-Hadamard(g, u) + clamped SwiGLU + pre-Hadamard(down) + int16 quantize
/// for one `(gate, up)` row of length `n` (multiple of 128).
///
/// # Safety
/// All scale buffers must hold >= `2 * n` bytes, `g_row`/`u_row` >= `n` floats,
/// `xq_d` >= `n` `i16`s, and `xsc_d` must be valid.
#[allow(clippy::too_many_arguments)]
pub unsafe fn stq_pair1_post_swiglu_pre_quant_avx2(
    svh_g: *const u8,
    svh_u: *const u8,
    suh_d: *const u8,
    g_row: *mut f32,
    u_row: *mut f32,
    n: usize,
    limit: f32,
    xq_d: *mut i16,
    xsc_d: *mut f64,
) {
    #[cfg(target_arch = "x86_64")]
    {
        lk_stq_pair1_post_swiglu_pre_quant(
            svh_g, svh_u, suh_d, g_row, u_row, n as i32, limit, xq_d, xsc_d,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (svh_g, svh_u, suh_d, g_row, u_row, n, limit, xq_d, xsc_d);
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x_row(k: usize) -> Vec<f32> {
        (0..k).map(|i| ((i as f32) * 0.017).sin() * 0.5).collect()
    }

    fn reference(dtype: QuantType, src: &[u8], x: &[f32]) -> f32 {
        let mut w = vec![0f32; x.len()];
        gguf::dequant::dequantize_into(dtype, src, &mut w).unwrap();
        w.iter().zip(x).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn avx2_kernels_match_reference() {
        if !cpu_supported() {
            eprintln!("avx2+fma not available, skipping");
            return;
        }
        let k = 512;
        let x = x_row(k);
        for (dtype, n, pack) in [
            (
                QuantType::Q8_0,
                34,
                gguf::dequant::quantize_row_q8_0 as fn(&[f32], &mut Vec<u8>),
            ),
            (QuantType::Q4_0, 18, gguf::dequant::quantize_row_q4_0),
        ] {
            let mut src = Vec::new();
            pack(&x, &mut src);
            assert_eq!(src.len(), k / 32 * n);
            let r = reference(dtype, &src, &x);
            let got = match dtype {
                QuantType::Q8_0 => unsafe { gemv_q8_0_avx2(&src, &x) },
                _ => unsafe { gemv_q4_0_avx2(&src, &x) },
            };
            assert!(
                (got - r).abs() < 1e-4 * r.abs().max(1.0),
                "{dtype}: {got} vs {r}"
            );
        }
    }

    #[test]
    fn q4k_kernel_matches_reference() {
        if !cpu_supported() {
            return;
        }
        let k = 512;
        let x = x_row(k);
        // deterministic pseudo-random Q4_K blocks
        let mut src = vec![0u8; k / 256 * 144];
        let mut s = 7u64;
        for b in src.chunks_mut(144) {
            for x in b.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *x = (s >> 33) as u8;
            }
            b[0] = 0x00;
            b[1] = 0x3c; // d = 1.0
            b[2] = 0x00;
            b[3] = 0x38; // dmin = 0.5
        }
        let r = reference(QuantType::Q4K, &src, &x);
        let got = unsafe { gemv_q4_k_avx2(&src, &x) };
        assert!((got - r).abs() < 1e-4 * r.abs().max(1.0), "{got} vs {r}");
    }

    #[test]
    fn q5k_and_q6k_kernels_match_reference() {
        if !cpu_supported() {
            return;
        }
        let k = 512;
        let x = x_row(k);
        let mut s = 99u64;
        // Q5_K (176 B / 256)
        let mut q5 = vec![0u8; k / 256 * 176];
        for b in q5.chunks_mut(176) {
            for v in b.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *v = (s >> 33) as u8;
            }
            b[0] = 0x00;
            b[1] = 0x38; // d = 0.5
            b[2] = 0x00;
            b[3] = 0x34; // dmin = 0.25
        }
        let r5 = reference(QuantType::Q5K, &q5, &x);
        let g5 = unsafe { gemv_q5_k_avx2(&q5, &x) };
        assert!(
            (g5 - r5).abs() < 1e-4 * r5.abs().max(1.0),
            "Q5_K: {g5} vs {r5}"
        );

        // Q6_K (210 B / 256)
        let mut q6 = vec![0u8; k / 256 * 210];
        for b in q6.chunks_mut(210) {
            for v in b.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *v = (s >> 33) as u8;
            }
            b[208] = 0x00;
            b[209] = 0x34; // d = 0.25
        }
        let r6 = reference(QuantType::Q6K, &q6, &x);
        let g6 = unsafe { gemv_q6_k_avx2(&q6, &x) };
        assert!(
            (g6 - r6).abs() < 1e-4 * r6.abs().max(1.0),
            "Q6_K: {g6} vs {r6}"
        );
    }

    #[test]
    fn mxfp4_and_iq4nl_kernels_match_reference() {
        if !cpu_supported() {
            return;
        }
        let k = 512;
        let x = x_row(k);
        let mut mx = Vec::new();
        gguf::dequant::quantize_row_mxfp4(&x, &mut mx);
        let r_mx = reference(QuantType::Mxfp4, &mx, &x);
        let got_mx = unsafe { gemv_mxfp4_avx2(&mx, &x) };
        assert!(
            (got_mx - r_mx).abs() < 1e-4 * r_mx.abs().max(1.0),
            "MXFP4: {got_mx} vs {r_mx}"
        );

        // Random valid IQ4_NL blocks
        let mut iq4 = vec![0u8; k / 32 * 18];
        let mut s = 1337u64;
        for b in iq4.chunks_mut(18) {
            for v in b.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *v = (s >> 33) as u8;
            }
            b[0] = 0x00;
            b[1] = 0x38; // d = 0.5
        }
        let r_iq = reference(QuantType::Iq4Nl, &iq4, &x);
        let got_iq = unsafe { gemv_iq4_nl_avx2(&iq4, &x) };
        assert!(
            (got_iq - r_iq).abs() < 1e-4 * r_iq.abs().max(1.0),
            "IQ4_NL: {got_iq} vs {r_iq}"
        );

        // Batched MXFP4 gate_up + down (m=1 and m=5) vs reference
        let n = 64;
        let k2 = 128;
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut down = Vec::new();
        for r in 0..n {
            let row: Vec<f32> = (0..k2)
                .map(|c| (((r * 13 + c * 7) % 29) as f32 - 14.0) * 0.05)
                .collect();
            gguf::dequant::quantize_row_mxfp4(&row, &mut gate);
            let row2: Vec<f32> = (0..k2)
                .map(|c| (((r * 11 + c * 5) % 23) as f32 - 11.0) * 0.05)
                .collect();
            gguf::dequant::quantize_row_mxfp4(&row2, &mut up);
        }
        for r in 0..k2 {
            let row: Vec<f32> = (0..n)
                .map(|c| (((r * 17 + c * 3) % 31) as f32 - 15.0) * 0.05)
                .collect();
            gguf::dequant::quantize_row_mxfp4(&row, &mut down);
        }
        let mut gdq = vec![0f32; n * k2];
        let mut udq = vec![0f32; n * k2];
        let mut ddq = vec![0f32; k2 * n];
        gguf::dequant::dequantize_into(QuantType::Mxfp4, &gate, &mut gdq).unwrap();
        gguf::dequant::dequantize_into(QuantType::Mxfp4, &up, &mut udq).unwrap();
        gguf::dequant::dequantize_into(QuantType::Mxfp4, &down, &mut ddq).unwrap();
        for m in [1usize, 5] {
            let x_mat: Vec<f32> = (0..m * k2)
                .map(|i| ((i as f32) * 0.041).sin() * 0.8)
                .collect();
            let weights: Vec<f32> = (0..m).map(|t| 0.25 + 0.1 * t as f32).collect();
            let tok_idx: Vec<i32> = (0..m as i32).collect();
            let mut act = vec![0f32; m * n];
            let mut out = vec![0f32; m * k2];
            unsafe {
                mxfp4_gate_up_rows(
                    gate.as_ptr(),
                    up.as_ptr(),
                    7.0,
                    x_mat.as_ptr(),
                    m,
                    k2,
                    n,
                    0,
                    n,
                    act.as_mut_ptr(),
                );
                mxfp4_down_rows(
                    down.as_ptr(),
                    weights.as_ptr(),
                    act.as_ptr(),
                    m,
                    n,
                    k2,
                    0,
                    k2,
                    tok_idx.as_ptr(),
                    out.as_mut_ptr(),
                );
            }
            // Reference
            let mut out_ref = vec![0f32; m * k2];
            for t in 0..m {
                let xt = &x_mat[t * k2..(t + 1) * k2];
                let mut a = vec![0f32; n];
                for j in 0..n {
                    let g: f32 = gdq[j * k2..(j + 1) * k2]
                        .iter()
                        .zip(xt)
                        .map(|(w, v)| w * v)
                        .sum();
                    let u: f32 = udq[j * k2..(j + 1) * k2]
                        .iter()
                        .zip(xt)
                        .map(|(w, v)| w * v)
                        .sum();
                    let gc = g.min(7.0);
                    let uc = u.clamp(-7.0, 7.0);
                    a[j] = (gc / (1.0 + (-gc).exp())) * uc;
                }
                for i in 0..k2 {
                    let d: f32 = ddq[i * n..(i + 1) * n]
                        .iter()
                        .zip(&a)
                        .map(|(w, v)| w * v)
                        .sum();
                    out_ref[t * k2 + i] += d * weights[t];
                }
            }
            for (&a, &b) in out.iter().zip(&out_ref) {
                assert!((a - b).abs() < 1e-4, "m={m}: {a} vs {b}");
            }
        }
    }
}

const NVFP4_CODES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[inline]
fn ue4m3_to_f32(v: u8) -> f32 {
    if v == 0 || v == 0x7f {
        return 0.0;
    }
    let exp = (v >> 3) & 0xf;
    let man = (v & 7) as f32;
    let raw = if exp == 0 {
        man * 2.0f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2.0f32.powi(exp as i32 - 7)
    };
    raw * 0.5
}

fn gemv_nvfp4_scalar(src: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (b, blk) in src.as_chunks::<36>().0.iter().enumerate() {
        let xb = &x[b * 64..(b + 1) * 64];
        for s in 0..4 {
            let d = ue4m3_to_f32(blk[s]);
            let qs = &blk[4 + s * 8..4 + (s + 1) * 8];
            let mut acc = 0.0f32;
            for j in 0..8 {
                let q = qs[j];
                acc += NVFP4_CODES[(q & 0xf) as usize] as f32 * xb[s * 16 + j]
                    + NVFP4_CODES[(q >> 4) as usize] as f32 * xb[s * 16 + j + 8];
            }
            sum += d * acc;
        }
    }
    sum
}

/// Dot of one NVFP4 row (`k` values, `k / 64` 36-byte blocks) with `x` (AVX2+FMA
/// when available and enabled, otherwise pure Rust fallback).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub fn gemv_nvfp4_avx2(src: &[u8], x: &[f32]) -> f32 {
    assert!(
        x.len().is_multiple_of(64),
        "row length must be a multiple of 64"
    );
    assert_eq!(src.len(), x.len() / 64 * 36, "nvfp4 row has the wrong size");
    #[cfg(target_arch = "x86_64")]
    if c_kernels_enabled() {
        return unsafe { lk_gemv_nvfp4(src.as_ptr(), x.as_ptr(), x.len() as i32) };
    }
    gemv_nvfp4_scalar(src, x)
}

/// Dot of one NVFP4 row through a raw pointer (the CPU expert tier reads
/// page-locked host memory in place).
///
/// # Safety
/// `src` must hold `k / 64 * 36` readable bytes and `x` `k` floats; `k % 64 == 0`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub unsafe fn gemv_nvfp4_ptr(src: *const u8, x: *const f32, k: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if c_kernels_enabled() {
        return lk_gemv_nvfp4(src, x, k as i32);
    }
    let src_s = std::slice::from_raw_parts(src, k / 64 * 36);
    let x_s = std::slice::from_raw_parts(x, k);
    gemv_nvfp4_scalar(src_s, x_s)
}

/// Batched NVFP4 gate+up+SwiGLU over row range `[row_start..row_end)` for `m`
/// tokens (`x_mat` is `[m, k]`, `act_out` is `[m, n]`). Reads weights once for
/// up to 8 tokens.
///
/// # Safety
/// Pointers must be valid for the given shapes and AVX2+FMA must be available.
#[allow(clippy::too_many_arguments)]
pub unsafe fn nvfp4_gate_up_rows(
    gate: *const u8,
    up: *const u8,
    s_gate: f32,
    s_up: f32,
    limit: f32,
    x_mat: *const f32,
    m: usize,
    k: usize,
    n: usize,
    row_start: usize,
    row_end: usize,
    act_out: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    if c_kernels_enabled() {
        lk_nvfp4_gate_up_rows(
            gate,
            up,
            s_gate,
            s_up,
            limit,
            x_mat,
            m as i32,
            k as i32,
            n as i32,
            row_start as i32,
            row_end as i32,
            act_out,
        );
        return;
    }
    let stride = (k / 64) * 36;
    for tok in 0..m {
        let xr = std::slice::from_raw_parts(x_mat.add(tok * k), k);
        for j in row_start..row_end {
            let g_row = std::slice::from_raw_parts(gate.add(j * stride), stride);
            let u_row = std::slice::from_raw_parts(up.add(j * stride), stride);
            let mut gv = gemv_nvfp4_scalar(g_row, xr) * s_gate;
            let mut uv = gemv_nvfp4_scalar(u_row, xr) * s_up;
            if limit > 0.0 {
                if gv > limit {
                    gv = limit;
                }
                uv = uv.clamp(-limit, limit);
            }
            *act_out.add(tok * n + j) = (gv / (1.0 + (-gv).exp())) * uv;
        }
    }
}

/// Batched NVFP4 down projection + weighted accumulation over row range
/// `[row_start..row_end)` for `m` tokens (`act_mat` is `[m, n]`, `out_acc` is
/// `[total_tokens, hidden]`). Disjoint `[row_start..row_end)` ranges are safe
/// across threads without atomics.
///
/// # Safety
/// Pointers must be valid for the given shapes and AVX2+FMA must be available.
#[allow(clippy::too_many_arguments)]
pub unsafe fn nvfp4_down_rows(
    down: *const u8,
    s_down: f32,
    weights: *const f32,
    act_mat: *const f32,
    m: usize,
    n: usize,
    hidden: usize,
    row_start: usize,
    row_end: usize,
    tok_idx: *const i32,
    out_acc: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    if c_kernels_enabled() {
        lk_nvfp4_down_rows(
            down,
            s_down,
            weights,
            act_mat,
            m as i32,
            n as i32,
            hidden as i32,
            row_start as i32,
            row_end as i32,
            tok_idx,
            out_acc,
        );
        return;
    }
    let stride = (n / 64) * 36;
    for tok in 0..m {
        let ar = std::slice::from_raw_parts(act_mat.add(tok * n), n);
        let w = *weights.add(tok);
        let dst_row = if tok_idx.is_null() {
            tok
        } else {
            *tok_idx.add(tok) as usize
        };
        let out_row = out_acc.add(dst_row * hidden);
        for j in row_start..row_end {
            let d_row = std::slice::from_raw_parts(down.add(j * stride), stride);
            *out_row.add(j) += gemv_nvfp4_scalar(d_row, ar) * s_down * w;
        }
    }
}
/// Pre-packed Q8_0 activation block size: 128 bytes per 64 floats.
pub const NVFP4_Q8_BLOCK_BYTES: usize = 128;

/// Quantize `len` floats (multiple of 64) into `(len / 64) * 128` bytes of
/// pre-packed Q8_0 activation blocks for [`nvfp4_gate_up_rows_q8`] / [`nvfp4_down_rows_q8`].
///
/// # Safety
/// `src` must hold `len` floats, `dst` `(len / 64) * 128` writable bytes, `len % 64 == 0`, AVX2+FMA.
pub unsafe fn nvfp4_quant_act(src: *const f32, dst: *mut u8, len: usize) {
    assert!(
        c_kernels_enabled(),
        "nvfp4_quant_act requires enabled C/AVX2 kernels"
    );
    #[cfg(target_arch = "x86_64")]
    {
        lk_nvfp4_quant_act(src, dst, len as i32);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Quantize `len` FP16 values (`u16` bits, multiple of 64) directly into `(len / 64) * 128`
/// bytes of pre-packed Q8_0 activation blocks using AVX2+F16C when available.
///
/// # Safety
/// `src_f16` must hold `len` `u16`s, `dst` `(len / 64) * 128` writable bytes, `len % 64 == 0`, AVX2+FMA.
pub unsafe fn nvfp4_quant_act_f16(src_f16: *const u16, dst: *mut u8, len: usize) {
    assert!(
        c_kernels_enabled(),
        "nvfp4_quant_act_f16 requires enabled C/AVX2 kernels"
    );
    #[cfg(target_arch = "x86_64")]
    {
        lk_nvfp4_quant_act_f16(src_f16, dst, len as i32);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src_f16, dst, len);
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Convert `len` FP32 values to IEEE-754 binary16 bits (clamped to `[-65504, 65504]`).
///
/// # Safety
/// `src` must hold `len` readable `f32`s and `dst_f16` `len` writable `u16`s.
pub unsafe fn f32_to_f16_row(src: *const f32, dst_f16: *mut u16, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if c_kernels_enabled() {
            lk_f32_to_f16_row(src, dst_f16, len as i32);
            return;
        }
    }
    let s = std::slice::from_raw_parts(src, len);
    let d = std::slice::from_raw_parts_mut(dst_f16, len);
    for (dst, &f) in d.iter_mut().zip(s.iter()) {
        let clamped = f.clamp(-65504.0, 65504.0);
        let bits = clamped.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let mag = bits & 0x7fff_ffff;
        *dst = if mag > 0x477f_e000 {
            sign | 0x7bff
        } else if mag < 0x3880_0000 {
            let mant = (bits & 0x007f_ffff) | 0x0080_0000;
            let shift = 113i32 - (mag >> 23) as i32;
            if shift > 24 {
                sign
            } else {
                let sft = shift as u32;
                let rounded = mant + (1u32 << (sft - 1)) - 1 + ((mant >> sft) & 1);
                sign | ((rounded >> sft) as u16)
            }
        } else {
            let h = (mag - 0x3800_0000) >> 13;
            let rem = (mag - 0x3800_0000) & 0x1fff;
            let rounded = if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
                h + 1
            } else {
                h
            };
            sign | (rounded as u16)
        };
    }
}

/// Convert `len` IEEE-754 binary16 bits to FP32 values using AVX2+F16C when available.
///
/// # Safety
/// `src_f16` must hold `len` readable `u16`s and `dst` `len` writable `f32`s.
pub unsafe fn f16_to_f32_row(src_f16: *const u16, dst: *mut f32, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if c_kernels_enabled() {
            lk_f16_to_f32_row(src_f16, dst, len as i32);
            return;
        }
    }
    let s = std::slice::from_raw_parts(src_f16, len);
    let d = std::slice::from_raw_parts_mut(dst, len);
    for (out_f, &h) in d.iter_mut().zip(s.iter()) {
        let sign = ((h & 0x8000) as u32) << 16;
        let mut exp = ((h >> 10) & 0x1f) as u32;
        let mut mant = (h & 0x03ff) as u32;
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                exp = 1;
                while (mant & 0x0400) == 0 {
                    mant <<= 1;
                    exp -= 1;
                }
                mant &= 0x03ff;
                sign | ((exp + 112) << 23) | (mant << 13)
            }
        } else if exp == 31 {
            sign | 0x7f80_0000 | (mant << 13)
        } else {
            sign | ((exp + 112) << 23) | (mant << 13)
        };
        *out_f = f32::from_bits(bits);
    }
}

/// Batched Q8_0-activation AVX2 NVFP4 gate+up+SwiGLU (`vpmaddubsw` + `vpmaddwd`).
/// When `act_q8_out` is non-null and `row_start, row_end, n` are multiples of 64,
/// also quantizes the computed `[row_start..row_end)` SwiGLU slice while L1-hot.
///
/// # Safety
/// Pointers must be valid for the given shapes and AVX2+FMA must be available.
#[allow(clippy::too_many_arguments)]
pub unsafe fn nvfp4_gate_up_rows_q8(
    gate: *const u8,
    up: *const u8,
    s_gate: f32,
    s_up: f32,
    limit: f32,
    x_q8_ptrs: *const *const u8,
    m: usize,
    k: usize,
    n: usize,
    row_start: usize,
    row_end: usize,
    act_out: *mut f32,
    act_q8_out: *mut u8,
) {
    assert!(
        c_kernels_enabled(),
        "nvfp4_gate_up_rows_q8 requires enabled C/AVX2 kernels"
    );
    #[cfg(target_arch = "x86_64")]
    {
        lk_nvfp4_gate_up_rows_q8(
            gate,
            up,
            s_gate,
            s_up,
            limit,
            x_q8_ptrs,
            m as i32,
            k as i32,
            n as i32,
            row_start as i32,
            row_end as i32,
            act_out,
            act_q8_out,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            gate, up, s_gate, s_up, limit, x_q8_ptrs, m, k, n, row_start, row_end, act_out,
            act_q8_out,
        );
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

/// Batched Q8_0-activation AVX2 NVFP4 down projection + weighted accumulation.
///
/// # Safety
/// Pointers must be valid for the given shapes and AVX2+FMA must be available.
#[allow(clippy::too_many_arguments)]
pub unsafe fn nvfp4_down_rows_q8(
    down: *const u8,
    s_down: f32,
    weights: *const f32,
    act_q8: *const u8,
    m: usize,
    n: usize,
    hidden: usize,
    row_start: usize,
    row_end: usize,
    tok_idx: *const i32,
    out_acc: *mut f32,
) {
    assert!(
        c_kernels_enabled(),
        "nvfp4_down_rows_q8 requires enabled C/AVX2 kernels"
    );
    #[cfg(target_arch = "x86_64")]
    {
        lk_nvfp4_down_rows_q8(
            down,
            s_down,
            weights,
            act_q8,
            m as i32,
            n as i32,
            hidden as i32,
            row_start as i32,
            row_end as i32,
            tok_idx,
            out_acc,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            down, s_down, weights, act_q8, m, n, hidden, row_start, row_end, tok_idx, out_acc,
        );
        unreachable!("x86_64 C kernel called on non-x86_64");
    }
}

#[cfg(test)]
mod nvfp4_tests {
    use super::*;

    #[test]
    fn nvfp4_gemv_matches_dequant() {
        if !cpu_supported() {
            return;
        }
        let k = 192usize;
        let mut raw = vec![0u8; k / 64 * 36];
        let mut rng = 12345u64;
        for v in raw.iter_mut() {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *v = (rng >> 33) as u8;
        }
        for chunk in raw.chunks_mut(36) {
            for sc in &mut chunk[..4] {
                if *sc & 0x7f == 0x7f {
                    *sc &= !0x80;
                }
            }
        }
        let x: Vec<f32> = (0..k).map(|i| ((i * 7) % 13) as f32 / 3.0 - 2.0).collect();
        let mut dq = vec![0f32; k];
        gguf::dequant::dequantize_into(QuantType::Nvfp4, &raw, &mut dq).unwrap();
        let expected: f32 = dq.iter().zip(&x).map(|(w, xi)| w * xi).sum();
        let got = gemv_nvfp4_avx2(&raw, &x);
        assert!(
            (got - expected).abs() < 1e-4 * expected.abs().max(1.0),
            "{got} vs {expected}"
        );
    }

    #[test]
    fn nvfp4_q8_rows_match_fp32_all_m() {
        if !c_kernels_enabled() {
            return;
        }
        let k = 256usize;
        let n = 128usize;
        let row_bytes = (k / 64) * 36;
        let d_row_bytes = (n / 64) * 36;
        let mut rng = 0x9e3779b97f4a7c15u64;
        let mut next_u8 = || -> u8 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as u8
        };
        let mut make_mat = |rows: usize, rb: usize| {
            let mut v = vec![0u8; rows * rb];
            for chunk in v.chunks_mut(36) {
                for sc in &mut chunk[..4] {
                    // moderate UE4M3 scales in [0x20..0x48]
                    *sc = 0x20 + (next_u8() & 0x1f);
                }
                for b in &mut chunk[4..] {
                    *b = next_u8();
                }
            }
            v
        };
        let gate = make_mat(n, row_bytes);
        let up = make_mat(n, row_bytes);
        let down = make_mat(k, d_row_bytes);
        let s_gate = 0.05f32;
        let s_up = 0.04f32;
        let s_down = 0.03f32;
        let limit = 10.0f32;

        for m in [1usize, 2, 3, 4, 5, 8, 10] {
            let x_mat: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.031 + 0.1).sin() * 1.2)
                .collect();
            let weights: Vec<f32> = (0..m).map(|t| 0.3 + 0.1 * t as f32).collect();
            let tok_idx: Vec<i32> = (0..m as i32).collect();

            // Reference FP32 activation path
            let mut act_ref = vec![0.0f32; m * n];
            let mut out_ref = vec![0.0f32; m * k];
            unsafe {
                nvfp4_gate_up_rows(
                    gate.as_ptr(),
                    up.as_ptr(),
                    s_gate,
                    s_up,
                    limit,
                    x_mat.as_ptr(),
                    m,
                    k,
                    n,
                    0,
                    n,
                    act_ref.as_mut_ptr(),
                );
                nvfp4_down_rows(
                    down.as_ptr(),
                    s_down,
                    weights.as_ptr(),
                    act_ref.as_ptr(),
                    m,
                    n,
                    k,
                    0,
                    k,
                    tok_idx.as_ptr(),
                    out_ref.as_mut_ptr(),
                );
            }

            // New Q8_0 activation path
            let x_q8_stride = (k / 64) * NVFP4_Q8_BLOCK_BYTES;
            let mut x_q8 = vec![0u8; m * x_q8_stride];
            let mut x_ptrs = Vec::with_capacity(m);
            for t in 0..m {
                unsafe {
                    nvfp4_quant_act(
                        x_mat.as_ptr().add(t * k),
                        x_q8.as_mut_ptr().add(t * x_q8_stride),
                        k,
                    );
                }
                x_ptrs.push(unsafe { x_q8.as_ptr().add(t * x_q8_stride) });
            }
            let mut act_q8_f32 = vec![0.0f32; m * n];
            let mut act_q8 = vec![0u8; m * (n / 64) * NVFP4_Q8_BLOCK_BYTES];
            let mut out_q8 = vec![0.0f32; m * k];
            unsafe {
                nvfp4_gate_up_rows_q8(
                    gate.as_ptr(),
                    up.as_ptr(),
                    s_gate,
                    s_up,
                    limit,
                    x_ptrs.as_ptr(),
                    m,
                    k,
                    n,
                    0,
                    n,
                    act_q8_f32.as_mut_ptr(),
                    act_q8.as_mut_ptr(),
                );
                nvfp4_down_rows_q8(
                    down.as_ptr(),
                    s_down,
                    weights.as_ptr(),
                    act_q8.as_ptr(),
                    m,
                    n,
                    k,
                    0,
                    k,
                    tok_idx.as_ptr(),
                    out_q8.as_mut_ptr(),
                );
            }

            let mut max_diff = 0.0f32;
            let mut max_ref = 1e-6f32;
            for (&a, &b) in out_ref.iter().zip(&out_q8) {
                max_diff = max_diff.max((a - b).abs());
                max_ref = max_ref.max(a.abs());
            }
            let rel = max_diff / max_ref;
            assert!(
                rel < 0.02,
                "m={m}: Q8_0 NVFP4 diverged from FP32: max_diff={max_diff} max_ref={max_ref} rel={rel}"
            );
        }
    }

    #[test]
    fn stq_pair1_avx2_matches_reference() {
        if !cpu_supported() {
            return;
        }
        let (n_embd, n_ff) = (256usize, 128usize);
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u8 = || -> u8 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u8
        };

        // Test mixed-rate v8 expert (gu=0/24, up=8/40, down=20/64) across m=1, 3, 5, and m=10 (>8 tls_stq_a64 path)
        for (gu_r, up_r, d_r) in [(0u8, 4u8, 12u8), (5u8, 12u8, 20u8)] {
            let g_b = gguf::stq::stq_pair1_trellis_bytes(n_ff, n_embd, gu_r);
            let u_b = gguf::stq::stq_pair1_trellis_bytes(n_ff, n_embd, up_r);
            let d_b = gguf::stq::stq_pair1_trellis_bytes(n_embd, n_ff, d_r);
            let total = gguf::stq::stq_pair1_expert_blob_bytes(n_embd, n_ff, gu_r, up_r, d_r);
            let mut blob = vec![0u8; total];
            for b in &mut blob[..g_b + u_b + d_b] {
                *b = next_u8();
            }
            // Populate realistic small F16 Hadamard scale vectors (0.05..0.15)
            let tail_off = g_b + u_b + d_b;
            for (idx, chunk) in blob[tail_off..]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .enumerate()
            {
                let sign = if idx % 3 == 0 { -1.0f32 } else { 1.0f32 };
                let v = sign * (0.04 + 0.01 * ((idx % 7) as f32));
                chunk.copy_from_slice(&gguf::dequant::f32_to_f16(v).to_le_bytes());
            }

            for m in [1usize, 3, 5, 10] {
                let x: Vec<f32> = (0..m * n_embd)
                    .map(|i| ((i as f32) * 0.071).sin() * 0.4)
                    .collect();
                let mut ref_out = vec![0f32; m * n_embd];
                let mut got_out = vec![0f32; m * n_embd];
                gguf::stq::stq_pair1_expert_ref(
                    &blob,
                    gu_r,
                    up_r,
                    d_r,
                    &x,
                    m,
                    n_embd,
                    n_ff,
                    10.0,
                    &mut ref_out,
                );
                unsafe {
                    stq_pair1_expert_avx2(
                        &blob,
                        gu_r,
                        up_r,
                        d_r,
                        &x,
                        m,
                        n_embd,
                        n_ff,
                        10.0,
                        &mut got_out,
                    );
                }
                let max_diff = ref_out
                    .iter()
                    .zip(&got_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                let max_ref = ref_out.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                assert!(
                    max_diff / max_ref < 5e-3,
                    "PAIR1 ({gu_r},{up_r},{d_r}) m={m}: max_diff={max_diff:.3e} max_ref={max_ref:.3e}"
                );
            }
        }

        // Sweep ALL 21 PAIR1 rates (0..=20: covers share==1/2, rot==3/19, fast_direct/wrap) across m=1,2,5,9
        // and verify fused AVX2 post-Hadamard + vectorized exp(-gv) SwiGLU + pre-quant matches scalar.
        for r in 0u8..=20u8 {
            let g_b = gguf::stq::stq_pair1_trellis_bytes(n_ff, n_embd, r);
            let u_b = gguf::stq::stq_pair1_trellis_bytes(n_ff, n_embd, r);
            let d_b = gguf::stq::stq_pair1_trellis_bytes(n_embd, n_ff, r);
            let total = gguf::stq::stq_pair1_expert_blob_bytes(n_embd, n_ff, r, r, r);
            let mut blob = vec![0u8; total];
            for b in &mut blob[..g_b + u_b + d_b] {
                *b = next_u8();
            }
            let tail_off = g_b + u_b + d_b;
            for (idx, chunk) in blob[tail_off..]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .enumerate()
            {
                let sign = if idx % 2 == 0 { 1.0f32 } else { -1.0f32 };
                let v = sign * (0.03 + 0.012 * ((idx % 9) as f32));
                chunk.copy_from_slice(&gguf::dequant::f32_to_f16(v).to_le_bytes());
            }
            for m in [1usize, 2, 5, 9] {
                let x: Vec<f32> = (0..m * n_embd)
                    .map(|i| ((i as f32) * 0.093 - 0.17).sin() * 0.45)
                    .collect();
                let mut ref_out = vec![0f32; m * n_embd];
                let mut got_out = vec![0f32; m * n_embd];
                gguf::stq::stq_pair1_expert_ref(
                    &blob,
                    r,
                    r,
                    r,
                    &x,
                    m,
                    n_embd,
                    n_ff,
                    10.0,
                    &mut ref_out,
                );
                unsafe {
                    stq_pair1_expert_avx2(&blob, r, r, r, &x, m, n_embd, n_ff, 10.0, &mut got_out);
                }
                let max_diff = ref_out
                    .iter()
                    .zip(&got_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                let max_ref = ref_out.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                assert!(
                    max_diff / max_ref < 5e-3,
                    "PAIR1 sweep r={r} m={m}: max_diff={max_diff:.3e} max_ref={max_ref:.3e}"
                );
            }
            if r == 0 || r == 8 || r == 19 {
                let mut g_row: Vec<f32> = (0..n_ff)
                    .map(|i| ((i as f32) * 0.37).sin() * 14.0)
                    .collect();
                let mut u_row: Vec<f32> = (0..n_ff)
                    .map(|i| ((i as f32) * 0.23).cos() * 12.0)
                    .collect();
                let mut g_ref = g_row.clone();
                let mut u_ref = u_row.clone();
                let tail = &blob[tail_off..];
                let svh_g = &tail[2 * n_embd..2 * (n_embd + n_ff)];
                let svh_u = &tail[2 * (2 * n_embd + n_ff)..2 * (2 * n_embd + 2 * n_ff)];
                let suh_d = &tail[2 * (2 * n_embd + 2 * n_ff)..2 * (2 * n_embd + 3 * n_ff)];
                let mut xq_d = vec![0i16; n_ff];
                let mut xsc_d = 0.0f64;
                unsafe {
                    stq_pair1_post_swiglu_pre_quant_avx2(
                        svh_g.as_ptr(),
                        svh_u.as_ptr(),
                        suh_d.as_ptr(),
                        g_row.as_mut_ptr(),
                        u_row.as_mut_ptr(),
                        n_ff,
                        10.0,
                        xq_d.as_mut_ptr(),
                        &mut xsc_d,
                    );
                    stq_pair1_post_avx2(svh_g.as_ptr(), g_ref.as_mut_ptr(), 1, n_ff);
                    stq_pair1_post_avx2(svh_u.as_ptr(), u_ref.as_mut_ptr(), 1, n_ff);
                }
                let mut x_act = vec![0.0f32; n_ff];
                for i in 0..n_ff {
                    let gv = g_ref[i].min(10.0);
                    let uv = u_ref[i].clamp(-10.0, 10.0);
                    x_act[i] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                let mut xq_ref = vec![0i16; n_ff];
                let mut xsc_ref = 0.0f64;
                unsafe {
                    stq_pair1_pre_quant_avx2(
                        suh_d.as_ptr(),
                        x_act.as_ptr(),
                        1,
                        n_ff,
                        xq_ref.as_mut_ptr(),
                        &mut xsc_ref,
                    );
                }
                assert!((xsc_d - xsc_ref).abs() <= xsc_ref.abs() * 1e-5 + 1e-12);
                let max_q_diff = xq_d
                    .iter()
                    .zip(&xq_ref)
                    .map(|(a, b)| (a - b).abs())
                    .max()
                    .unwrap_or(0);
                assert!(
                    max_q_diff <= 1,
                    "post_swiglu_pre_quant r={r}: max_q_diff={max_q_diff}"
                );
            }
        }
    }

    #[test]
    fn stq_pair1_multiband_m1to5_tile_matches_full() {
        if !cpu_supported() {
            return;
        }
        let (k, n) = (256usize, 256usize);
        let (nt_start, nt_end, out_stride, nt_out_base) = (8usize, 16usize, 128usize, 8usize);
        let mut s = 0x517c_c1b7_2722_0a95u64;
        let mut next_byte = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 56) as u8
        };
        let to_f16 = |v: f32| -> [u8; 2] {
            let mut h = 0u16;
            unsafe { f32_to_f16_row(&v, &mut h, 1) };
            h.to_le_bytes()
        };
        let mut suh = vec![0u8; 2 * k];
        let mut svh = vec![0u8; 2 * n];
        for i in 0..k {
            let v = (((i as f32) * 0.13).cos() * 0.6) + 0.5;
            suh[2 * i..2 * i + 2].copy_from_slice(&to_f16(v));
        }
        for i in 0..n {
            let v = (((i as f32) * 0.17).sin() * 0.5) + 0.6;
            svh[2 * i..2 * i + 2].copy_from_slice(&to_f16(v));
        }
        for rate_idx in [0u8, 5, 11, 20] {
            let tbytes = gguf::stq::stq_pair1_trellis_bytes(n, k, rate_idx);
            let mut trellis = vec![0u8; tbytes];
            for b in &mut trellis {
                *b = next_byte();
            }
            let x_all: Vec<f32> = (0..5 * k)
                .map(|i| (((i as f32) * 0.037 + rate_idx as f32 * 0.11).sin()) * 0.8)
                .collect();
            let mut xq_all = vec![0i16; 5 * k];
            let mut xsc_all = vec![0.0f64; 5];
            unsafe {
                stq_pair1_pre_quant_avx2(
                    suh.as_ptr(),
                    x_all.as_ptr(),
                    5,
                    k,
                    xq_all.as_mut_ptr(),
                    xsc_all.as_mut_ptr(),
                );
            }
            let mut ref_m1_tile = vec![0.0f32; 5 * out_stride];
            for t in 0..5 {
                unsafe {
                    stq_pair1_matvec_rows_tile_avx2(
                        trellis.as_ptr(),
                        rate_idx,
                        xq_all[t * k..].as_ptr(),
                        &xsc_all[t],
                        1,
                        k,
                        n,
                        nt_start,
                        nt_end,
                        ref_m1_tile[t * out_stride..].as_mut_ptr(),
                        out_stride,
                        nt_out_base,
                    );
                }
            }
            for m in [1usize, 2, 3, 4, 5] {
                let mut full = vec![0.0f32; m * n];
                let mut tiled = vec![0.0f32; m * out_stride];
                unsafe {
                    stq_pair1_matvec_avx2(
                        &trellis,
                        rate_idx,
                        &suh,
                        &svh,
                        &x_all[..m * k],
                        m,
                        k,
                        n,
                        &mut full,
                    );
                    stq_pair1_matvec_rows_tile_avx2(
                        trellis.as_ptr(),
                        rate_idx,
                        xq_all.as_ptr(),
                        xsc_all.as_ptr(),
                        m,
                        k,
                        n,
                        nt_start,
                        nt_end,
                        tiled.as_mut_ptr(),
                        out_stride,
                        nt_out_base,
                    );
                }
                let mut tiled_post = tiled.clone();
                unsafe {
                    stq_pair1_post_avx2(
                        svh[2 * nt_start * 16..].as_ptr(),
                        tiled_post.as_mut_ptr(),
                        m,
                        out_stride,
                    );
                }
                let col0 = nt_start * 16;
                for t in 0..m {
                    for c in 0..out_stride {
                        assert_eq!(
                            tiled[t * out_stride + c].to_bits(),
                            ref_m1_tile[t * out_stride + c].to_bits(),
                            "bit mismatch vs m=1: rate={rate_idx} m={m} t={t} c={c}"
                        );
                        let diff = (tiled_post[t * out_stride + c] - full[t * n + col0 + c]).abs();
                        assert!(
                            diff < 1e-5,
                            "diff vs full matvec: rate={rate_idx} m={m} t={t} c={c} diff={diff}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn nvfp4_q8_batched_m_ge_5_matches_m1_bit_exact() {
        if !c_kernels_enabled() {
            return;
        }
        let k = 256usize;
        let n = 128usize;
        let row_bytes = (k / 64) * 36;
        let d_row_bytes = (n / 64) * 36;
        let mut rng = 0x517c_c1b7_2722_0a95u64;
        let mut next_u8 = || -> u8 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 33) as u8
        };
        let mut make_mat = |rows: usize, rb: usize| {
            let mut v = vec![0u8; rows * rb];
            for chunk in v.chunks_mut(36) {
                for sc in &mut chunk[..4] {
                    *sc = 0x20 + (next_u8() & 0x1f);
                }
                for b in &mut chunk[4..] {
                    *b = next_u8();
                }
            }
            v
        };
        let gate = make_mat(n, row_bytes);
        let up = make_mat(n, row_bytes);
        let down = make_mat(k, d_row_bytes);
        let (s_gate, s_up, s_down, limit) = (0.05f32, 0.04f32, 0.03f32, 10.0f32);
        let x_q8_stride = (k / 64) * NVFP4_Q8_BLOCK_BYTES;
        let act_q8_stride = (n / 64) * NVFP4_Q8_BLOCK_BYTES;

        // Exercise mc = 4, 3, 2, 1 in nvfp4_q8_dot_2r_mc and odd row_end tails.
        for m in [5usize, 7, 9, 13] {
            let x_mat: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.023 + 0.17).sin() * 1.1)
                .collect();
            let weights: Vec<f32> = (0..m).map(|t| 0.25 + 0.07 * t as f32).collect();
            let tok_idx: Vec<i32> = (0..m as i32).collect();

            let mut x_q8 = vec![0u8; m * x_q8_stride];
            let mut x_ptrs = Vec::with_capacity(m);
            for t in 0..m {
                unsafe {
                    nvfp4_quant_act(
                        x_mat.as_ptr().add(t * k),
                        x_q8.as_mut_ptr().add(t * x_q8_stride),
                        k,
                    );
                }
                x_ptrs.push(unsafe { x_q8.as_ptr().add(t * x_q8_stride) });
            }

            // 1) gate+up with fused Q8 re-quantization over even [0..n) rows,
            //    followed by down over odd [0..k-1) rows (covers 1-row odd tail!).
            let mut act_batched = vec![0.0f32; m * n];
            let mut act_q8_batched = vec![0u8; m * act_q8_stride];
            let mut out_batched = vec![0.0f32; m * k];
            let mut act_single = vec![0.0f32; m * n];
            let mut act_q8_single = vec![0u8; m * act_q8_stride];
            let mut out_single = vec![0.0f32; m * k];

            unsafe {
                nvfp4_gate_up_rows_q8(
                    gate.as_ptr(),
                    up.as_ptr(),
                    s_gate,
                    s_up,
                    limit,
                    x_ptrs.as_ptr(),
                    m,
                    k,
                    n,
                    0,
                    n,
                    act_batched.as_mut_ptr(),
                    act_q8_batched.as_mut_ptr(),
                );
                nvfp4_down_rows_q8(
                    down.as_ptr(),
                    s_down,
                    weights.as_ptr(),
                    act_q8_batched.as_ptr(),
                    m,
                    n,
                    k,
                    0,
                    k - 1,
                    tok_idx.as_ptr(),
                    out_batched.as_mut_ptr(),
                );

                for (t, &xp) in x_ptrs.iter().enumerate() {
                    let tp = [xp];
                    nvfp4_gate_up_rows_q8(
                        gate.as_ptr(),
                        up.as_ptr(),
                        s_gate,
                        s_up,
                        limit,
                        tp.as_ptr(),
                        1,
                        k,
                        n,
                        0,
                        n,
                        act_single.as_mut_ptr().add(t * n),
                        act_q8_single.as_mut_ptr().add(t * act_q8_stride),
                    );
                    nvfp4_down_rows_q8(
                        down.as_ptr(),
                        s_down,
                        &weights[t],
                        act_q8_single.as_ptr().add(t * act_q8_stride),
                        1,
                        n,
                        k,
                        0,
                        k - 1,
                        &tok_idx[t],
                        out_single.as_mut_ptr(),
                    );
                }
            }

            assert_eq!(
                act_batched, act_single,
                "m={m}: fused gate_up act_out mismatch vs m=1"
            );
            assert_eq!(
                act_q8_batched, act_q8_single,
                "m={m}: fused gate_up act_q8_out mismatch vs m=1"
            );
            let max_down_diff = out_batched
                .iter()
                .zip(&out_single)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_down_diff < 1e-6,
                "m={m}: batched down mismatch vs m=1: max_diff={max_down_diff}"
            );

            // 2) gate+up with act_q8_out = NULL over odd [0..n-1) rows.
            let mut act_null_batched = vec![0.0f32; m * n];
            let mut act_null_single = vec![0.0f32; m * n];
            unsafe {
                nvfp4_gate_up_rows_q8(
                    gate.as_ptr(),
                    up.as_ptr(),
                    s_gate,
                    s_up,
                    limit,
                    x_ptrs.as_ptr(),
                    m,
                    k,
                    n,
                    0,
                    n - 1,
                    act_null_batched.as_mut_ptr(),
                    std::ptr::null_mut(),
                );
                for (t, &xp) in x_ptrs.iter().enumerate() {
                    let tp = [xp];
                    nvfp4_gate_up_rows_q8(
                        gate.as_ptr(),
                        up.as_ptr(),
                        s_gate,
                        s_up,
                        limit,
                        tp.as_ptr(),
                        1,
                        k,
                        n,
                        0,
                        n - 1,
                        act_null_single.as_mut_ptr().add(t * n),
                        std::ptr::null_mut(),
                    );
                }
            }
            assert_eq!(
                act_null_batched, act_null_single,
                "m={m}: null-q8 odd gate_up mismatch vs m=1"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn dot_f32_asm_matches_scalar() {
        if !cpu_supported() {
            return;
        }
        for n in [0usize, 1, 7, 8, 15, 31, 32, 33, 63, 64, 100, 1536, 4096] {
            let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013 - 0.5).sin()).collect();
            let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.029 + 0.2).cos()).collect();
            let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let got = unsafe { dot_f32_avx2(&a, &b) };
            let tol = 1e-4 * expected.abs().max(1.0);
            assert!(
                (got - expected).abs() < tol,
                "n={n}: got={got} expected={expected}"
            );
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn gather_e4m3_matches_dequant_bit_exact() {
        if !cpu_supported() {
            return;
        }
        // Exhaustively verify all 256 byte codes plus multi-row Engram-shaped (96-col) gathers.
        let all_bytes: Vec<u8> = (0u8..=255u8).collect();
        let mut ref_all = vec![0.0f32; 256];
        gguf::dequant::dequantize_into(QuantType::E4M3, &all_bytes, &mut ref_all).unwrap();
        let mut got_all = vec![0.0f32; 256];
        unsafe { gather_e4m3_rows(&all_bytes, &[0], 256, &mut got_all) };
        for i in 0..256 {
            if ref_all[i].is_nan() {
                assert!(got_all[i].is_nan(), "code {i:#x} expected NaN");
            } else {
                assert_eq!(
                    got_all[i].to_bits(),
                    ref_all[i].to_bits(),
                    "code {i:#x}: got {} vs ref {}",
                    got_all[i],
                    ref_all[i]
                );
            }
        }
        // Multi-row gather (64 rows of 96 cols = Hy4 Engram shape)
        let cols = 96usize;
        let table_rows = 128usize;
        let mut table = vec![0u8; table_rows * cols];
        let mut rng = 0x517cc1b727220a95u64;
        for b in &mut table {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut v = (rng >> 33) as u8;
            if (v & 0x7f) == 0x7f {
                v = 0x38;
            }
            *b = v;
        }
        let ids: Vec<u32> = (0..64)
            .map(|i| ((i * 37 + 11) % table_rows) as u32)
            .collect();
        let mut got = vec![0.0f32; ids.len() * cols];
        unsafe { gather_e4m3_rows(&table, &ids, cols, &mut got) };
        let mut expected = vec![0.0f32; cols];
        for (r, &id) in ids.iter().enumerate() {
            let off = id as usize * cols;
            gguf::dequant::dequantize_into(QuantType::E4M3, &table[off..off + cols], &mut expected)
                .unwrap();
            for c in 0..cols {
                assert_eq!(
                    got[r * cols + c].to_bits(),
                    expected[c].to_bits(),
                    "row {r} col {c}"
                );
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn f32_reduce_add_strided_matches_scalar() {
        if !cpu_supported() {
            return;
        }
        for n_workers in [1usize, 2, 4, 5, 7, 20] {
            for len in [1usize, 7, 8, 15, 32, 768] {
                let stride = len + 13;
                let base: Vec<f32> = (0..n_workers * stride)
                    .map(|i| ((i as f32) * 0.019 - 0.3).sin())
                    .collect();
                let mut got = vec![0.0f32; len];
                unsafe {
                    f32_reduce_add_strided(got.as_mut_ptr(), base.as_ptr(), stride, n_workers, len);
                }
                for c in 0..len {
                    let mut exp = 0.0f32;
                    for w in 0..n_workers {
                        exp += base[w * stride + c];
                    }
                    assert!(
                        (got[c] - exp).abs() < 1e-5 * exp.abs().max(1.0),
                        "w={n_workers} len={len} c={c}: got={} exp={exp}",
                        got[c]
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn nvfp4_down_rows_q8_tiled_matches_scalar() {
        if !c_kernels_enabled() {
            return;
        }
        let (n, hidden) = (128usize, 195usize); // non-multiple of 64 to exercise odd tail + partial tile
        let nb = n / 64;
        let stride = nb * 36;
        let mut down = vec![0u8; hidden * stride];
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for b in &mut down {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 56) as u8;
        }
        for blk in down.as_chunks_mut::<36>().0 {
            for sc in &mut blk[..4] {
                *sc = ((3 + (*sc % 4)) << 3) | (*sc & 7);
            }
        }
        for m in [5usize, 17, 35] {
            let m_total = m + 7;
            let act_f32: Vec<f32> = (0..m * n)
                .map(|i| ((i as f32) * 0.031 - 0.7).sin() * 0.5)
                .collect();
            let mut act_q8 = vec![0u8; m * nb * 128];
            for t in 0..m {
                unsafe {
                    nvfp4_quant_act(
                        act_f32[t * n..].as_ptr(),
                        act_q8[t * nb * 128..].as_mut_ptr(),
                        n,
                    );
                }
            }
            let weights: Vec<f32> = (0..m).map(|t| 0.1 + 0.02 * (t as f32)).collect();
            let tok_idx: Vec<i32> = (0..m).map(|t| ((t * 5 + 1) % m_total) as i32).collect();
            let s_down = 0.25f32;
            let mut got = vec![0.125f32; m_total * hidden];
            let mut exp = got.clone();
            unsafe {
                nvfp4_down_rows_q8(
                    down.as_ptr(),
                    s_down,
                    weights.as_ptr(),
                    act_q8.as_ptr(),
                    m,
                    n,
                    hidden,
                    0,
                    hidden,
                    tok_idx.as_ptr(),
                    got.as_mut_ptr(),
                );
            }
            // Reference: call m=1 one token at a time (uses the un-tiled m=1 path).
            for t in 0..m {
                let w1 = [weights[t]];
                let ti1 = [tok_idx[t]];
                unsafe {
                    nvfp4_down_rows_q8(
                        down.as_ptr(),
                        s_down,
                        w1.as_ptr(),
                        act_q8[t * nb * 128..].as_ptr(),
                        1,
                        n,
                        hidden,
                        0,
                        hidden,
                        ti1.as_ptr(),
                        exp.as_mut_ptr(),
                    );
                }
            }
            let max_d = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_d < 1e-5, "m={m} max_d={max_d}");
        }
    }

    #[test]
    fn f16_to_f32_row_roundtrip_matches_scalar() {
        let mut xs: Vec<f32> = (0..133)
            .map(|i| ((i as f32) - 66.0) * 0.125 + ((i as f32) * 0.37).sin() * 2.5)
            .collect();
        xs[0] = 0.0;
        xs[1] = -0.0;
        xs[2] = 65504.0;
        xs[3] = -65504.0;
        xs[4] = 1e-6; // subnormal in fp16
        let mut f16 = vec![0u16; xs.len()];
        let mut rt = vec![0f32; xs.len()];
        unsafe {
            f32_to_f16_row(xs.as_ptr(), f16.as_mut_ptr(), xs.len());
            f16_to_f32_row(f16.as_ptr(), rt.as_mut_ptr(), xs.len());
        }
        for i in 0..xs.len() {
            let h = f16[i];
            let sign = ((h & 0x8000) as u32) << 16;
            let mut exp = ((h >> 10) & 0x1f) as u32;
            let mut mant = (h & 0x03ff) as u32;
            let ref_bits = if exp == 0 {
                if mant == 0 {
                    sign
                } else {
                    exp = 1;
                    while (mant & 0x0400) == 0 {
                        mant <<= 1;
                        exp -= 1;
                    }
                    mant &= 0x03ff;
                    sign | ((exp + 112) << 23) | (mant << 13)
                }
            } else if exp == 31 {
                sign | 0x7f80_0000 | (mant << 13)
            } else {
                sign | ((exp + 112) << 23) | (mant << 13)
            };
            assert_eq!(rt[i].to_bits(), ref_bits, "mismatch at {i}: h={h:#x}");
        }
    }
}
