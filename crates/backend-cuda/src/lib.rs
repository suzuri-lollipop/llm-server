//! CUDA backend.
//!
//! The kernels live in `kernels/lk_cuda.cu` and are compiled by `build.rs`
//! with nvcc into a static library exposing a C ABI (the "thin C ABI" kernel
//! boundary of the plan). Weights are uploaded once; Q8_0 / Q4_0 / Q4_K stay
//! packed and are dequantized in registers by the GEMV kernels, everything
//! else is dequantized to FP32 on the host before upload.
//!
//! Paged KV storage follows the CPU backend's layout exactly, so the same
//! scheduler drives both and the logit-equivalence test compares them.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, RwLock};

use engine_core::{
    ComputeBackend, EngineError, ForwardContext, QuantType, Result, RopeType, SamplingParams,
    TensorHandle, WeightData,
};

/// Real kernels (compiled by `build.rs` with nvcc).
#[cfg(cuda_kernels)]
mod ffi {
    use std::ffi::{c_char, c_void};
    extern "C" {
        pub fn lk_cuda_init(
            device: i32,
            cc_major: *mut i32,
            cc_minor: *mut i32,
            name: *mut c_char,
            name_len: i32,
        ) -> i32;
        pub fn lk_cuda_memory(device: i32, free: *mut usize, total: *mut usize) -> i32;
        pub fn lk_cuda_malloc(bytes: usize) -> *mut c_void;
        pub fn lk_cuda_free(p: *mut c_void);
        pub fn lk_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn lk_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
        pub fn lk_cuda_memset(dst: *mut c_void, value: i32, bytes: usize) -> i32;
        pub fn lk_cuda_synchronize() -> i32;
        pub fn lk_cuda_last_error() -> *const c_char;
        pub fn lk_rmsnorm(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            rows: i32,
            cols: i32,
            eps: f32,
        ) -> i32;
        pub fn lk_rope(
            x: *mut f32,
            pos: *const i32,
            n_tokens: i32,
            n_heads: i32,
            head_dim: i32,
            theta: f32,
            rope_type: i32,
            rot_dim: i32,
        ) -> i32;
        pub fn lk_silu_mul(g: *const f32, u: *const f32, out: *mut f32, n: i32) -> i32;
        pub fn lk_silu(x: *const f32, out: *mut f32, n: i32) -> i32;
        pub fn lk_mul(a: *const f32, b: *const f32, out: *mut f32, n: i32) -> i32;
        pub fn lk_add(a: *const f32, b: *const f32, out: *mut f32, n: i32) -> i32;
        pub fn lk_sigmoid(x: *const f32, out: *mut f32, n: i32) -> i32;
        pub fn lk_mul_rows(x: *const f32, s: *const f32, out: *mut f32, m: i32, n: i32) -> i32;
        pub fn lk_embedding(
            table: *const f32,
            ids: *const i32,
            out: *mut f32,
            n_tokens: i32,
            hidden: i32,
        ) -> i32;
        pub fn lk_gather_rows(
            x: *const f32,
            rows: *const i32,
            out: *mut f32,
            n_rows: i32,
            cols: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_f32(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_gemm_f32(
            x: *const f32,
            w: *const f32,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_dequant_rows(
            dtype: i32,
            src: *const u8,
            out: *mut f32,
            rows: i32,
            cols: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q8_0(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q4_0(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        pub fn lk_cuda_gemv_q4_k(
            x: *const f32,
            w: *const u8,
            out: *mut f32,
            m: i32,
            k: i32,
            n: i32,
        ) -> i32;
        #[allow(dead_code)]
        pub fn lk_argmax(logits: *const f32, rows: i32, cols: i32, out: *mut i32) -> i32;
        pub fn lk_kv_write(
            k: *const f32,
            v: *const f32,
            kc: *mut f32,
            vc: *mut f32,
            slots: *const i32,
            n_tokens: i32,
            row_len: i32,
        ) -> i32;
        pub fn lk_attention(
            q: *const f32,
            kc: *const f32,
            vc: *const f32,
            cu: *const i32,
            lens: *const i32,
            tables: *const i32,
            max_blocks: i32,
            block_size: i32,
            n_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            n_tokens: i32,
            out: *mut f32,
        ) -> i32;
        pub fn lk_kv_copy(
            kc: *mut f32,
            vc: *mut f32,
            src: *const i32,
            dst: *const i32,
            n: i32,
            block_size: i32,
            row_len: i32,
        ) -> i32;
        pub fn lk_copy_f32(src: *const f32, dst: *mut f32, n: usize) -> i32;
    }
}

/// Runtime stubs when nvcc was not available: every call fails loudly.
#[cfg(not(cuda_kernels))]
mod ffi {
    use std::ffi::{c_char, c_void};
    pub unsafe fn lk_cuda_init(_: i32, _: *mut i32, _: *mut i32, _: *mut c_char, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_memory(_: i32, _: *mut usize, _: *mut usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_malloc(_: usize) -> *mut c_void {
        core::ptr::null_mut()
    }
    pub unsafe fn lk_cuda_free(_: *mut c_void) {}
    pub unsafe fn lk_cuda_memcpy_h2d(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_memcpy_d2h(_: *mut c_void, _: *const c_void, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_memset(_: *mut c_void, _: i32, _: usize) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_synchronize() -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_last_error() -> *const c_char {
        b"cuda kernels not compiled (nvcc missing or LK_CUDA_DISABLE set)\0".as_ptr()
            as *const c_char
    }
    pub unsafe fn lk_rmsnorm(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: f32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_rope(
        _: *mut f32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: f32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_silu_mul(_: *const f32, _: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_add(_: *const f32, _: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_sigmoid(_: *const f32, _: *mut f32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_mul_rows(_: *const f32, _: *const f32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_embedding(_: *const f32, _: *const i32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_gather_rows(_: *const f32, _: *const i32, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_f32(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_gemm_f32(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_dequant_rows(_: i32, _: *const u8, _: *mut f32, _: i32, _: i32) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q8_0(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q4_0(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_cuda_gemv_q4_k(
        _: *const f32,
        _: *const u8,
        _: *mut f32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_argmax(_: *const f32, _: i32, _: i32, _: *mut i32) -> i32 {
        -1
    }
    pub unsafe fn lk_kv_write(
        _: *const f32,
        _: *const f32,
        _: *mut f32,
        _: *mut f32,
        _: *const i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_attention(
        _: *const f32,
        _: *const f32,
        _: *const f32,
        _: *const i32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: *mut f32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_kv_copy(
        _: *mut f32,
        _: *mut f32,
        _: *const i32,
        _: *const i32,
        _: i32,
        _: i32,
        _: i32,
    ) -> i32 {
        -1
    }
    pub unsafe fn lk_copy_f32(_: *const f32, _: *mut f32, _: usize) -> i32 {
        -1
    }
}

fn check(code: i32, what: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        std::ffi::CStr::from_ptr(ffi::lk_cuda_last_error())
            .to_string_lossy()
            .into_owned()
    };
    Err(EngineError::BackendOp {
        backend: "cuda".into(),
        msg: format!("{what}: {msg}"),
    })
}

/// Device memory buffer (element count in f32 units unless noted).
pub struct DeviceBuffer {
    ptr: *mut c_void,
    pub len: usize,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    fn alloc(len: usize) -> Result<Self> {
        let bytes = len * 4;
        let ptr = unsafe { ffi::lk_cuda_malloc(bytes) };
        if ptr.is_null() {
            return Err(EngineError::Backend(format!(
                "cuda: failed to allocate {bytes} bytes"
            )));
        }
        Ok(Self { ptr, len })
    }

    pub fn as_ptr(&self) -> *const f32 {
        self.ptr as *const f32
    }

    pub fn as_mut_ptr(&self) -> *mut f32 {
        self.ptr as *mut f32
    }

    /// Upload f32 values.
    fn from_slice(data: &[f32]) -> Result<Self> {
        let b = Self::alloc(data.len())?;
        check(
            unsafe { ffi::lk_cuda_memcpy_h2d(b.ptr, data.as_ptr() as *const _, data.len() * 4) },
            "memcpy h2d",
        )?;
        Ok(b)
    }

    /// Upload raw bytes (packed weights); `len` is the byte count here.
    fn from_bytes(data: &[u8]) -> Result<Self> {
        let b = Self::alloc(data.len().div_ceil(4))?;
        check(
            unsafe { ffi::lk_cuda_memcpy_h2d(b.ptr, data.as_ptr() as *const _, data.len()) },
            "memcpy h2d",
        )?;
        Ok(b)
    }

    fn to_vec(&self, len: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; len];
        check(
            unsafe { ffi::lk_cuda_memcpy_d2h(out.as_mut_ptr() as *mut _, self.ptr, len * 4) },
            "memcpy d2h",
        )?;
        Ok(out)
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        unsafe { ffi::lk_cuda_free(self.ptr) }
    }
}

enum CudaWeight {
    F32 {
        rows: usize,
        cols: usize,
        data: DeviceBuffer,
    },
    Packed {
        dtype: QuantType,
        rows: usize,
        cols: usize,
        data: DeviceBuffer,
    },
}

impl CudaWeight {
    fn rows(&self) -> usize {
        match self {
            CudaWeight::F32 { rows, .. } | CudaWeight::Packed { rows, .. } => *rows,
        }
    }
    fn cols(&self) -> usize {
        match self {
            CudaWeight::F32 { cols, .. } | CudaWeight::Packed { cols, .. } => *cols,
        }
    }
}

struct CudaKvLayer {
    block_size: usize,
    num_blocks: usize,
    num_kv_heads: usize,
    head_dim: usize,
    k: DeviceBuffer,
    v: DeviceBuffer,
}

#[derive(Clone, Debug)]
pub struct CudaOptions {
    pub device: i32,
    /// Keep Q8_0/Q4_0/Q4_K packed (register dequantization in the GEMV).
    pub packed: bool,
    /// Use the tiled GEMM above this many query tokens.
    pub gemm_threshold: usize,
}

impl Default for CudaOptions {
    fn default() -> Self {
        Self {
            device: 0,
            packed: true,
            gemm_threshold: 8,
        }
    }
}

pub struct CudaBackend {
    options: CudaOptions,
    weights: RwLock<HashMap<String, Arc<CudaWeight>>>,
    kv: RwLock<HashMap<String, Arc<CudaKvLayer>>>,
    device_name: String,
}

impl CudaBackend {
    pub fn new(options: CudaOptions) -> Result<Self> {
        let mut name = [0u8; 256];
        let (mut maj, mut min) = (0, 0);
        check(
            unsafe {
                ffi::lk_cuda_init(
                    options.device,
                    &mut maj,
                    &mut min,
                    name.as_mut_ptr() as *mut _,
                    name.len() as i32,
                )
            },
            "init",
        )?;
        let end = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        let device_name = String::from_utf8_lossy(&name[..end]).into_owned();
        Ok(Self {
            options,
            weights: RwLock::new(HashMap::new()),
            kv: RwLock::new(HashMap::new()),
            device_name: format!("{device_name} (sm_{maj}{min})"),
        })
    }

    /// True when the kernels were compiled in.
    pub fn kernels_available() -> bool {
        cfg!(cuda_kernels)
    }

    pub fn memory_info(&self) -> Result<(usize, usize)> {
        let (mut f, mut t) = (0usize, 0usize);
        check(
            unsafe { ffi::lk_cuda_memory(self.options.device, &mut f, &mut t) },
            "meminfo",
        )?;
        Ok((f, t))
    }

    fn weight(&self, prefix: &str) -> Result<Arc<CudaWeight>> {
        self.weights
            .read()
            .expect("weights")
            .get(prefix)
            .cloned()
            .ok_or_else(|| EngineError::MissingWeight(prefix.to_string()))
    }

    fn buf<'a>(&self, t: &'a TensorHandle) -> Result<&'a Arc<DeviceBuffer>> {
        t.expect_payload::<Arc<DeviceBuffer>>("cuda")
    }

    fn tensor(shape: Vec<usize>, data: DeviceBuffer) -> TensorHandle {
        TensorHandle::new(shape, Arc::new(Arc::new(data)))
    }

    /// `x[m,k] @ w[n,k]^T` with GEMV / GEMM / packed dispatch.
    fn matmul(
        &self,
        x: &Arc<DeviceBuffer>,
        m: usize,
        k: usize,
        w: &CudaWeight,
        n: usize,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let out = DeviceBuffer::alloc(m * n)?;
        let gemv = profile.matmul_kernel(m) == engine_core::MatmulKernel::Gemv;
        let r = match w {
            CudaWeight::F32 { data, .. } if gemv && m <= 4 => unsafe {
                ffi::lk_cuda_gemv_f32(
                    x.as_ptr(),
                    data.as_ptr(),
                    out.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    n as i32,
                )
            },
            CudaWeight::F32 { data, .. } => unsafe {
                ffi::lk_gemm_f32(
                    x.as_ptr(),
                    data.as_ptr(),
                    out.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    n as i32,
                )
            },
            CudaWeight::Packed { dtype, data, .. } if gemv && m <= 4 => match dtype {
                QuantType::Q8_0 => unsafe {
                    ffi::lk_cuda_gemv_q8_0(
                        x.as_ptr(),
                        data.as_ptr() as *const u8,
                        out.as_mut_ptr(),
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q4_0 => unsafe {
                    ffi::lk_cuda_gemv_q4_0(
                        x.as_ptr(),
                        data.as_ptr() as *const u8,
                        out.as_mut_ptr(),
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                QuantType::Q4K => unsafe {
                    ffi::lk_cuda_gemv_q4_k(
                        x.as_ptr(),
                        data.as_ptr() as *const u8,
                        out.as_mut_ptr(),
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                },
                other => {
                    return Err(EngineError::Backend(format!(
                        "no CUDA GEMV kernel for {other}"
                    )))
                }
            },
            // prefill with packed weights: dequantize to scratch on the device
            CudaWeight::Packed { dtype, data, .. } => {
                let dt = match dtype {
                    QuantType::Q8_0 => 8,
                    QuantType::Q4_0 => 2,
                    QuantType::Q4K => 12,
                    other => {
                        return Err(EngineError::Backend(format!(
                            "no dequant kernel for {other}"
                        )))
                    }
                };
                let scratch = DeviceBuffer::alloc(w.rows() * k)?;
                check(
                    unsafe {
                        ffi::lk_cuda_dequant_rows(
                            dt,
                            data.as_ptr() as *const u8,
                            scratch.as_mut_ptr(),
                            w.rows() as i32,
                            k as i32,
                        )
                    },
                    "dequant_rows",
                )?;
                let r = unsafe {
                    ffi::lk_gemm_f32(
                        x.as_ptr(),
                        scratch.as_ptr(),
                        out.as_mut_ptr(),
                        m as i32,
                        k as i32,
                        n as i32,
                    )
                };
                check(r, "gemm")?;
                return Ok(Self::tensor(vec![m, n], out));
            }
        };
        check(r, "matmul")?;
        Ok(Self::tensor(vec![m, n], out))
    }
}

impl ComputeBackend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn device_description(&self) -> String {
        self.device_name.clone()
    }

    fn load_weight(&self, prefix: &str, weight: WeightData) -> Result<()> {
        let (rows, cols) = if weight.shape.len() == 2 {
            (weight.shape[0], weight.shape[1])
        } else {
            (1, weight.shape[0])
        };
        // the embedding kernel reads f32 rows, so only linear weights stay packed
        let packed_ok = self.options.packed
            && !prefix.ends_with("embed_tokens")
            && matches!(
                weight.dtype,
                QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Q4K
            );
        let w = if packed_ok {
            CudaWeight::Packed {
                dtype: weight.dtype,
                rows,
                cols,
                data: DeviceBuffer::from_bytes(&weight.data)?,
            }
        } else {
            let f = gguf::dequant::dequantize_weight(&weight)?;
            CudaWeight::F32 {
                rows,
                cols,
                data: DeviceBuffer::from_slice(&f)?,
            }
        };
        self.weights
            .write()
            .expect("weights")
            .insert(prefix.to_string(), Arc::new(w));
        Ok(())
    }

    fn has_weight(&self, prefix: &str) -> bool {
        self.weights.read().expect("weights").contains_key(prefix)
    }

    fn weight_shape(&self, prefix: &str) -> Option<Vec<usize>> {
        self.weights
            .read()
            .expect("weights")
            .get(prefix)
            .map(|w| vec![w.rows(), w.cols()])
    }

    fn embedding(&self, input_ids: &[u32], prefix: &str) -> Result<TensorHandle> {
        let w = self.weight(prefix)?;
        let hidden = w.cols();
        let CudaWeight::F32 { data, .. } = &*w else {
            return Err(EngineError::Backend(format!(
                "{prefix}: embedding must be f32 on cuda"
            )));
        };
        let ids_int = DeviceBuffer::alloc(input_ids.len())?;
        check(
            unsafe {
                ffi::lk_cuda_memcpy_h2d(
                    ids_int.as_mut_ptr() as *mut _,
                    input_ids.as_ptr() as *const _,
                    input_ids.len() * 4,
                )
            },
            "ids",
        )?;
        let out = DeviceBuffer::alloc(input_ids.len() * hidden)?;
        check(
            unsafe {
                ffi::lk_embedding(
                    data.as_ptr(),
                    ids_int.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    input_ids.len() as i32,
                    hidden as i32,
                )
            },
            "embedding",
        )?;
        Ok(Self::tensor(vec![input_ids.len(), hidden], out))
    }

    fn linear(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let w = self.weight(weight_prefix)?;
        let (m, k) = input.try_dims2(weight_prefix)?;
        if w.cols() != k {
            return Err(EngineError::WeightShape {
                prefix: weight_prefix.to_string(),
                expected: vec![k],
                got: vec![w.cols()],
            });
        }
        let x = self.buf(input)?;
        self.matmul(x, m, k, &w, w.rows(), profile)
    }

    fn lm_head(
        &self,
        hidden: &TensorHandle,
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let prefix = if self.has_weight("lm_head") {
            "lm_head"
        } else {
            "model.embed_tokens"
        };
        self.linear(hidden, prefix, profile)
    }

    fn rmsnorm(&self, input: &TensorHandle, weight_prefix: &str, eps: f32) -> Result<TensorHandle> {
        let w = self.weight(weight_prefix)?;
        let CudaWeight::F32 { data, .. } = &*w else {
            return Err(EngineError::Backend(format!(
                "{weight_prefix}: norm must be f32"
            )));
        };
        let (rows, cols) = input.try_dims2(weight_prefix)?;
        let x = self.buf(input)?;
        let out = DeviceBuffer::alloc(rows * cols)?;
        check(
            unsafe {
                ffi::lk_rmsnorm(
                    x.as_ptr(),
                    data.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    eps,
                )
            },
            "rmsnorm",
        )?;
        Ok(Self::tensor(vec![rows, cols], out))
    }

    fn rmsnorm_per_head(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        eps: f32,
        head_dim: usize,
    ) -> Result<TensorHandle> {
        let x = self.buf(input)?;
        let (rows, cols) = input.try_dims2(weight_prefix)?;
        if cols % head_dim != 0 {
            return Err(EngineError::TensorShape(format!(
                "{weight_prefix}: {cols} % {head_dim}"
            )));
        }
        // view as [rows * n_heads, head_dim], then restore the logical shape
        let flat =
            TensorHandle::matrix(rows * (cols / head_dim), head_dim, Arc::new(Arc::clone(x)));
        let normed = self.rmsnorm(&flat, weight_prefix, eps)?;
        Ok(TensorHandle::new(vec![rows, cols], normed.payload_arc()))
    }

    fn rope(
        &self,
        input: &TensorHandle,
        positions: &[u32],
        theta: f32,
        rope_type: RopeType,
        head_dim: usize,
        rot_dim: usize,
    ) -> Result<TensorHandle> {
        let rot_dim = if rot_dim == 0 { head_dim } else { rot_dim };
        let x = self.buf(input)?;
        let (rows, cols) = input.try_dims2("rope")?;
        if positions.len() != rows || cols % head_dim != 0 {
            return Err(EngineError::TensorShape("rope: shape mismatch".into()));
        }
        if rope_type == RopeType::None {
            return Ok(input.clone());
        }
        // out-of-place: copy then rotate
        let out = DeviceBuffer::alloc(rows * cols)?;
        check(
            unsafe { ffi::lk_copy_f32(x.as_ptr(), out.as_mut_ptr(), rows * cols) },
            "copy",
        )?;
        let pos = DeviceBuffer::alloc(positions.len())?;
        check(
            unsafe {
                ffi::lk_cuda_memcpy_h2d(
                    pos.as_mut_ptr() as *mut _,
                    positions.as_ptr() as *const _,
                    positions.len() * 4,
                )
            },
            "positions",
        )?;
        let rt = if rope_type == RopeType::NeoX { 0 } else { 1 };
        check(
            unsafe {
                ffi::lk_rope(
                    out.as_mut_ptr(),
                    pos.as_ptr() as *const i32,
                    rows as i32,
                    (cols / head_dim) as i32,
                    head_dim as i32,
                    theta,
                    rt,
                    rot_dim as i32,
                )
            },
            "rope",
        )?;
        Ok(Self::tensor(vec![rows, cols], out))
    }

    fn add(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        let (x, y) = (self.buf(a)?, self.buf(b)?);
        let out = DeviceBuffer::alloc(x.len)?;
        check(
            unsafe { ffi::lk_add(x.as_ptr(), y.as_ptr(), out.as_mut_ptr(), x.len as i32) },
            "add",
        )?;
        Ok(Self::tensor(a.shape().to_vec(), out))
    }

    fn gather_rows(&self, input: &TensorHandle, rows: &[u32]) -> Result<TensorHandle> {
        let x = self.buf(input)?;
        let (_, cols) = input.try_dims2("gather_rows")?;
        let idx = DeviceBuffer::alloc(rows.len())?;
        check(
            unsafe {
                ffi::lk_cuda_memcpy_h2d(
                    idx.as_mut_ptr() as *mut _,
                    rows.as_ptr() as *const _,
                    rows.len() * 4,
                )
            },
            "rows",
        )?;
        let out = DeviceBuffer::alloc(rows.len() * cols)?;
        check(
            unsafe {
                ffi::lk_gather_rows(
                    x.as_ptr(),
                    idx.as_ptr() as *const i32,
                    out.as_mut_ptr(),
                    rows.len() as i32,
                    cols as i32,
                )
            },
            "gather_rows",
        )?;
        Ok(Self::tensor(vec![rows.len(), cols], out))
    }

    fn silu(&self, x: &TensorHandle) -> Result<TensorHandle> {
        let xb = self.buf(x)?;
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe { ffi::lk_silu(xb.as_ptr(), out.as_mut_ptr(), xb.len as i32) },
            "silu",
        )?;
        Ok(Self::tensor(x.shape().to_vec(), out))
    }

    fn mul(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        let (xb, yb) = (self.buf(a)?, self.buf(b)?);
        let out = DeviceBuffer::alloc(xb.len)?;
        check(
            unsafe { ffi::lk_mul(xb.as_ptr(), yb.as_ptr(), out.as_mut_ptr(), xb.len as i32) },
            "mul",
        )?;
        Ok(Self::tensor(a.shape().to_vec(), out))
    }

    fn reshape(&self, x: &TensorHandle, rows: usize, cols: usize) -> Result<TensorHandle> {
        Ok(TensorHandle::new(vec![rows, cols], x.payload_arc()))
    }

    fn split_cols(&self, x: &TensorHandle, a: usize) -> Result<(TensorHandle, TensorHandle)> {
        let (_, cols) = x.try_dims2("split_cols")?;
        let v = self.get_floats(x)?;
        let rows = v.len() / cols;
        let (mut l, mut r) = (
            Vec::with_capacity(rows * a),
            Vec::with_capacity(rows * (cols - a)),
        );
        for t in 0..rows {
            l.extend_from_slice(&v[t * cols..t * cols + a]);
            r.extend_from_slice(&v[t * cols + a..(t + 1) * cols]);
        }
        Ok((
            Self::tensor(vec![rows, a], DeviceBuffer::from_slice(&l)?),
            Self::tensor(vec![rows, cols - a], DeviceBuffer::from_slice(&r)?),
        ))
    }
    fn repeat_groups(&self, x: &TensorHandle, groups: usize) -> Result<TensorHandle> {
        let (rows, n) = x.try_dims2("repeat_groups")?;
        let v = self.get_floats(x)?;
        let mut out = vec![0f32; rows * groups * n];
        for t in 0..rows {
            for g in 0..groups {
                out[t * groups * n + g * n..t * groups * n + (g + 1) * n]
                    .copy_from_slice(&v[t * n..(t + 1) * n]);
            }
        }
        Ok(Self::tensor(
            vec![rows, groups * n],
            DeviceBuffer::from_slice(&out)?,
        ))
    }
    fn l2norm_groups(&self, x: &TensorHandle, groups: usize, eps: f32) -> Result<TensorHandle> {
        let rows = x.shape().first().copied().unwrap_or(1);
        let mut v = self.get_floats(x)?;
        let n = v.len() / rows / groups.max(1);
        for r in 0..rows * groups {
            let g = &mut v[r * n..(r + 1) * n];
            let norm = g.iter().map(|a| a * a).sum::<f32>().sqrt();
            for a in g.iter_mut() {
                *a *= 1.0 / norm.max(eps);
            }
        }
        Ok(Self::tensor(
            x.shape().to_vec(),
            DeviceBuffer::from_slice(&v)?,
        ))
    }
    fn mul_group_scale(
        &self,
        x: &TensorHandle,
        s: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle> {
        let rows = x.shape().first().copied().unwrap_or(1);
        let mut v = self.get_floats(x)?;
        let sv = self.get_floats(s)?;
        let n = v.len() / rows / groups.max(1);
        for r in 0..rows * groups {
            for a in &mut v[r * n..(r + 1) * n] {
                *a *= sv[r];
            }
        }
        Ok(Self::tensor(
            x.shape().to_vec(),
            DeviceBuffer::from_slice(&v)?,
        ))
    }
    fn ple_gate(&self, a: &TensorHandle, b: &TensorHandle, groups: usize) -> Result<TensorHandle> {
        let rows = a.shape().first().copied().unwrap_or(1);
        let (av, bv) = (self.get_floats(a)?, self.get_floats(b)?);
        let n = av.len() / rows / groups.max(1);
        let mut out = vec![0f32; rows * groups];
        for r in 0..rows * groups {
            let s: f32 = av[r * n..(r + 1) * n]
                .iter()
                .zip(&bv[r * n..(r + 1) * n])
                .map(|(x, y)| x * y)
                .sum::<f32>()
                / (n as f32).sqrt();
            out[r] = 1.0 / (1.0 + (-s.signum() * s.abs().max(1e-6).sqrt()).exp());
        }
        Ok(Self::tensor(
            vec![rows, groups],
            DeviceBuffer::from_slice(&out)?,
        ))
    }
    fn rmsnorm_groups(
        &self,
        _x: &TensorHandle,
        _gamma_prefix: &str,
        _groups: usize,
        _eps: f32,
    ) -> Result<TensorHandle> {
        Err(EngineError::Backend(
            "cuda: qwen4 hyper-connections not implemented yet (use --backend cpu)".into(),
        ))
    }
    fn group_mean(&self, _x: &TensorHandle, _groups: usize) -> Result<TensorHandle> {
        Err(EngineError::Backend(
            "cuda: qwen4 hyper-connections not implemented yet (use --backend cpu)".into(),
        ))
    }
    fn add_grouped_scale(
        &self,
        _res: &TensorHandle,
        _block: &TensorHandle,
        _w: &TensorHandle,
        _groups: usize,
    ) -> Result<TensorHandle> {
        Err(EngineError::Backend(
            "cuda: qwen4 hyper-connections not implemented yet (use --backend cpu)".into(),
        ))
    }
    fn allocate_recurrent_state(
        &self,
        _layer_prefix: &str,
        _c: usize,
        _h: usize,
        _heads: usize,
        _d: usize,
    ) -> Result<()> {
        Err(EngineError::Backend(
            "cuda: qwen4 recurrent layers not implemented yet (use --backend cpu)".into(),
        ))
    }
    fn reset_recurrent_state(&self, _request_id: u64) {}
    fn depthwise_conv1d(
        &self,
        _l: &str,
        _x: &TensorHandle,
        _w: &str,
        _d: usize,
        _ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        Err(EngineError::Backend(
            "cuda: qwen4 recurrent layers not implemented yet (use --backend cpu)".into(),
        ))
    }
    fn gated_delta_net(
        &self,
        _l: &str,
        _q: &TensorHandle,
        _k: &TensorHandle,
        _v: &TensorHandle,
        _g: &TensorHandle,
        _b: &TensorHandle,
        _ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        Err(EngineError::Backend(
            "cuda: qwen4 recurrent layers not implemented yet (use --backend cpu)".into(),
        ))
    }

    fn sigmoid(&self, x: &TensorHandle) -> Result<TensorHandle> {
        let b = self.buf(x)?;
        let out = DeviceBuffer::alloc(b.len)?;
        check(
            unsafe { ffi::lk_sigmoid(b.as_ptr(), out.as_mut_ptr(), b.len as i32) },
            "sigmoid",
        )?;
        Ok(Self::tensor(x.shape().to_vec(), out))
    }

    fn mul_rows(&self, x: &TensorHandle, scale: &TensorHandle) -> Result<TensorHandle> {
        let (xb, sb) = (self.buf(x)?, self.buf(scale)?);
        let (m, n) = x.try_dims2("mul_rows")?;
        let s = if sb.len == m {
            Arc::clone(sb)
        } else {
            return Err(EngineError::TensorShape(format!(
                "mul_rows: scale len {} for {m} rows",
                sb.len
            )));
        };
        let out = DeviceBuffer::alloc(m * n)?;
        check(
            unsafe {
                ffi::lk_mul_rows(
                    xb.as_ptr(),
                    s.as_ptr(),
                    out.as_mut_ptr(),
                    m as i32,
                    n as i32,
                )
            },
            "mul_rows",
        )?;
        Ok(Self::tensor(vec![m, n], out))
    }

    fn silu_mul(&self, gate: &TensorHandle, up: &TensorHandle) -> Result<TensorHandle> {
        let (g, u) = (self.buf(gate)?, self.buf(up)?);
        let out = DeviceBuffer::alloc(g.len)?;
        check(
            unsafe { ffi::lk_silu_mul(g.as_ptr(), u.as_ptr(), out.as_mut_ptr(), g.len as i32) },
            "silu_mul",
        )?;
        Ok(Self::tensor(gate.shape().to_vec(), out))
    }

    fn attention(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        let (qb, kb, vb) = (self.buf(q)?, self.buf(k)?, self.buf(v)?);
        let (n_tokens, q_cols) = q.try_dims2("attention q")?;
        let layer = self
            .kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .cloned()
            .ok_or_else(|| {
                EngineError::Backend(format!("attention: no KV cache for {layer_prefix}"))
            })?;
        let (hd, n_kv) = (layer.head_dim, layer.num_kv_heads);
        // The warp-per-(token,head) kernel splits head_dim across 32 lanes; it
        // is only correct for head_dim <= 32. Fail closed rather than silently
        // computing the first 32 dims and leaving the rest garbage (real Qwen4
        // uses head_dim 256). See docs/review for the tiled-kernel follow-up.
        if hd > 32 {
            return Err(EngineError::Backend(format!(
                "cuda attention: head_dim {hd} > 32 is not supported by the current kernel (use --backend cpu)"
            )));
        }
        let n_heads = q_cols / hd;
        let row_len = n_kv * hd;
        let slots: Vec<i32> = ctx.slot_mapping.to_vec();
        let cu: Vec<i32> = ctx.cu_seqlens_q.to_vec();
        let seq_lens: Vec<i32> = ctx.seq_lens.to_vec();
        let d_slots = DeviceBuffer::alloc(slots.len())?;
        let d_cu = DeviceBuffer::alloc(cu.len())?;
        let d_lens = DeviceBuffer::alloc(seq_lens.len())?;
        let d_tables = DeviceBuffer::alloc(ctx.block_tables.len())?;
        check(
            unsafe {
                ffi::lk_cuda_memcpy_h2d(
                    d_slots.as_mut_ptr() as *mut _,
                    slots.as_ptr() as *const _,
                    slots.len() * 4,
                )
            },
            "slots",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_memcpy_h2d(
                    d_cu.as_mut_ptr() as *mut _,
                    cu.as_ptr() as *const _,
                    cu.len() * 4,
                )
            },
            "cu",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_memcpy_h2d(
                    d_lens.as_mut_ptr() as *mut _,
                    seq_lens.as_ptr() as *const _,
                    seq_lens.len() * 4,
                )
            },
            "lens",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_memcpy_h2d(
                    d_tables.as_mut_ptr() as *mut _,
                    ctx.block_tables.as_ptr() as *const _,
                    ctx.block_tables.len() * 4,
                )
            },
            "tables",
        )?;
        check(
            unsafe {
                ffi::lk_kv_write(
                    kb.as_ptr(),
                    vb.as_ptr(),
                    layer.k.as_mut_ptr(),
                    layer.v.as_mut_ptr(),
                    d_slots.as_ptr() as *const i32,
                    n_tokens as i32,
                    row_len as i32,
                )
            },
            "kv_write",
        )?;
        let out = DeviceBuffer::alloc(n_tokens * q_cols)?;
        check(
            unsafe {
                ffi::lk_attention(
                    qb.as_ptr(),
                    layer.k.as_ptr(),
                    layer.v.as_ptr(),
                    d_cu.as_ptr() as *const i32,
                    d_lens.as_ptr() as *const i32,
                    d_tables.as_ptr() as *const i32,
                    ctx.max_blocks_per_seq as i32,
                    layer.block_size as i32,
                    n_heads as i32,
                    n_kv as i32,
                    hd as i32,
                    n_tokens as i32,
                    out.as_mut_ptr(),
                )
            },
            "attention",
        )?;
        Ok(Self::tensor(vec![n_tokens, q_cols], out))
    }

    fn topk_softmax(
        &self,
        router_logits: &TensorHandle,
        k: usize,
        normalize: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        // small tensors: route through the CPU implementation
        let x = self.get_floats(router_logits)?;
        let (_, e) = router_logits.try_dims2("router")?;
        let cpu = backend_cpu::CpuBackend::default();
        let t = TensorHandle::matrix(x.len() / e, e, Arc::new(x));
        cpu.topk_softmax(&t, k, normalize)
    }

    fn moe(
        &self,
        input: &TensorHandle,
        prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        profile: engine_core::KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let (m, hidden) = input.try_dims2("moe")?;
        let kk = topk_ids.len() / m.max(1);
        let mut by_expert: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
        for t in 0..m {
            for j in 0..kk {
                by_expert
                    .entry(topk_ids[t * kk + j] as usize)
                    .or_default()
                    .push((t, topk_weights[t * kk + j]));
            }
        }
        let mut acc: Option<TensorHandle> = None;
        for (e, members) in by_expert {
            if members.is_empty() {
                continue;
            }
            let rows: Vec<u32> = members.iter().map(|&(t, _)| t as u32).collect();
            let xe = self.gather_rows(input, &rows)?;
            let gate = self.linear(&xe, &format!("{prefix}.{e}.gate_proj"), profile)?;
            let up = self.linear(&xe, &format!("{prefix}.{e}.up_proj"), profile)?;
            let act = self.silu_mul(&gate, &up)?;
            let down = self.linear(&act, &format!("{prefix}.{e}.down_proj"), profile)?;
            let scales: Vec<f32> = members.iter().map(|&(_, w)| w).collect();
            let scale_t = Self::tensor(vec![members.len()], DeviceBuffer::from_slice(&scales)?);
            let weighted = self.mul_rows(&down, &scale_t)?;
            // scatter-add into the output
            let contrib = self.get_floats(&weighted)?;
            match &mut acc {
                None => {
                    let mut out = vec![0f32; m * hidden];
                    for (i, &(t, _)) in members.iter().enumerate() {
                        for c in 0..hidden {
                            out[t * hidden + c] += contrib[i * hidden + c];
                        }
                    }
                    acc = Some(Self::tensor(
                        vec![m, hidden],
                        DeviceBuffer::from_slice(&out)?,
                    ));
                }
                Some(_) => {
                    let cur = self.get_floats(acc.as_ref().unwrap())?;
                    let mut out = cur;
                    for (i, &(t, _)) in members.iter().enumerate() {
                        for c in 0..hidden {
                            out[t * hidden + c] += contrib[i * hidden + c];
                        }
                    }
                    acc = Some(Self::tensor(
                        vec![m, hidden],
                        DeviceBuffer::from_slice(&out)?,
                    ));
                }
            }
        }
        acc.ok_or_else(|| EngineError::InvalidArgument("moe: no experts selected".into()))
    }

    fn argmax(&self, logits: &TensorHandle) -> Result<Vec<u32>> {
        let x = self.get_floats(logits)?;
        let (rows, cols) = logits.try_dims2("argmax")?;
        Ok((0..rows)
            .map(|r| backend_cpu::sampling::argmax(&x[r * cols..(r + 1) * cols]))
            .collect())
    }

    fn sample_next_tokens(
        &self,
        logits: &TensorHandle,
        num_seqs: usize,
        params: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        let x = self.get_floats(logits)?;
        let (_, cols) = logits.try_dims2("logits")?;
        let mut out = vec![0u32; num_seqs];
        for r in 0..num_seqs {
            let mut rng = backend_cpu::SmallRng::new(
                params[r]
                    .seed
                    .unwrap_or_else(backend_cpu::SmallRng::seed_from_entropy),
            );
            out[r] =
                backend_cpu::sampling::sample(&x[r * cols..(r + 1) * cols], &params[r], &mut rng);
        }
        Ok(out)
    }

    fn allocate_kv_cache(
        &self,
        layer_prefix: &str,
        num_blocks: usize,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut kv = self.kv.write().expect("kv");
        if let Some(l) = kv.get(layer_prefix) {
            if l.num_blocks == num_blocks
                && l.block_size == block_size
                && l.num_kv_heads == num_kv_heads
                && l.head_dim == head_dim
            {
                return Ok(());
            }
        }
        let n = num_blocks * block_size * num_kv_heads * head_dim;
        let k = DeviceBuffer::alloc(n)?;
        let v = DeviceBuffer::alloc(n)?;
        check(
            unsafe { ffi::lk_cuda_memset(k.as_mut_ptr() as *mut _, 0, n * 4) },
            "memset k",
        )?;
        check(
            unsafe { ffi::lk_cuda_memset(v.as_mut_ptr() as *mut _, 0, n * 4) },
            "memset v",
        )?;
        kv.insert(
            layer_prefix.to_string(),
            Arc::new(CudaKvLayer {
                block_size,
                num_blocks,
                num_kv_heads,
                head_dim,
                k,
                v,
            }),
        );
        Ok(())
    }

    fn kv_num_blocks(&self, layer_prefix: &str) -> Option<usize> {
        self.kv
            .read()
            .expect("kv")
            .get(layer_prefix)
            .map(|l| l.num_blocks)
    }

    fn kv_copy_blocks(&self, src_blocks: &[i32], dst_blocks: &[i32]) -> Result<()> {
        let src =
            DeviceBuffer::from_slice(&src_blocks.iter().map(|&b| b as f32).collect::<Vec<_>>())?;
        let mut s = vec![0u8; src_blocks.len() * 4];
        for (i, &b) in src_blocks.iter().enumerate() {
            s[i * 4..i * 4 + 4].copy_from_slice(&b.to_le_bytes());
        }
        let mut d = vec![0u8; dst_blocks.len() * 4];
        for (i, &b) in dst_blocks.iter().enumerate() {
            d[i * 4..i * 4 + 4].copy_from_slice(&b.to_le_bytes());
        }
        let ds = DeviceBuffer::from_bytes(&s)?;
        let dd = DeviceBuffer::from_bytes(&d)?;
        drop(src);
        let kv = self.kv.read().expect("kv");
        for l in kv.values() {
            check(
                unsafe {
                    ffi::lk_kv_copy(
                        l.k.as_mut_ptr(),
                        l.v.as_mut_ptr(),
                        ds.as_ptr() as *const i32,
                        dd.as_ptr() as *const i32,
                        src_blocks.len() as i32,
                        l.block_size as i32,
                        (l.num_kv_heads * l.head_dim) as i32,
                    )
                },
                "kv_copy",
            )?;
        }
        Ok(())
    }

    fn get_floats(&self, t: &TensorHandle) -> Result<Vec<f32>> {
        let b = self.buf(t)?;
        check(unsafe { ffi::lk_cuda_synchronize() }, "sync")?;
        b.to_vec(b.len)
    }

    fn synchronize(&self) {
        unsafe { ffi::lk_cuda_synchronize() };
    }
}

// Re-exported so `verify` can build the backend through the feature flag.
pub fn device_buffer_len(t: &TensorHandle) -> Option<usize> {
    t.payload::<Arc<DeviceBuffer>>().map(|b| b.len)
}

#[cfg(all(test, cuda_kernels))]
mod tests {
    use super::*;
    use engine_core::{ForwardContext, KernelDispatchProfile};

    fn rng_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    fn backend() -> CudaBackend {
        CudaBackend::new(CudaOptions::default()).unwrap()
    }

    /// Upload host values as a CUDA tensor.
    fn up(_b: &CudaBackend, v: Vec<f32>, shape: Vec<usize>) -> TensorHandle {
        let buf = DeviceBuffer::from_slice(&v).unwrap();
        TensorHandle::new(shape, Arc::new(Arc::new(buf)))
    }

    fn f32_bytes(v: &[f32]) -> bytes::Bytes {
        bytes::Bytes::from(v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    #[test]
    fn elementwise_and_norm_kernels_match_cpu() {
        let (b, cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (m, k) = (5usize, 64usize);
        let x = rng_vec(m * k, 1);
        let w: Vec<f32> = rng_vec(k, 2).iter().map(|v| 1.0 + v * 0.1).collect();
        let wd = WeightData::new(vec![k], QuantType::F32, f32_bytes(&w)).unwrap();
        b.load_weight("w", wd.clone()).unwrap();
        cpu.load_weight("w", wd).unwrap();
        let (tx, tx_cpu) = (
            up(&b, x.clone(), vec![m, k]),
            TensorHandle::new(vec![m, k], Arc::new(x.clone())),
        );
        let got = b.get_floats(&b.rmsnorm(&tx, "w", 1e-5).unwrap()).unwrap();
        let exp = cpu
            .get_floats(&cpu.rmsnorm(&tx_cpu, "w", 1e-5).unwrap())
            .unwrap();
        assert!(
            maxdiff(&got, &exp) < 1e-5,
            "rmsnorm {}",
            maxdiff(&got, &exp)
        );

        let g = rng_vec(m * k, 3);
        let (tg, tg_cpu) = (
            up(&b, g.clone(), vec![m, k]),
            TensorHandle::new(vec![m, k], Arc::new(g)),
        );
        let got = b.get_floats(&b.silu_mul(&tx, &tg).unwrap()).unwrap();
        let exp = cpu
            .get_floats(&cpu.silu_mul(&tx_cpu, &tg_cpu).unwrap())
            .unwrap();
        assert!(
            maxdiff(&got, &exp) < 1e-6,
            "silu_mul {}",
            maxdiff(&got, &exp)
        );
        let got = b.get_floats(&b.add(&tx, &tg).unwrap()).unwrap();
        let exp = cpu.get_floats(&cpu.add(&tx_cpu, &tg_cpu).unwrap()).unwrap();
        assert!(maxdiff(&got, &exp) < 1e-6, "add");
        for (rt, name) in [(RopeType::NeoX, "neox"), (RopeType::Norm, "norm")] {
            let pos = vec![0u32, 1, 2, 7, 9];
            let got = b
                .get_floats(&b.rope(&tx, &pos, 10000.0, rt, 16, 16).unwrap())
                .unwrap();
            let exp = cpu
                .get_floats(&cpu.rope(&tx_cpu, &pos, 10000.0, rt, 16, 16).unwrap())
                .unwrap();
            assert!(
                maxdiff(&got, &exp) < 1e-5,
                "rope {name} {}",
                maxdiff(&got, &exp)
            );
        }
        // per-head norm (its own 16-wide weight)
        let w16: Vec<f32> = (0..16).map(|i| 1.0 + 0.01 * i as f32).collect();
        let wd16 = WeightData::new(vec![16], QuantType::F32, f32_bytes(&w16)).unwrap();
        b.load_weight("w16", wd16.clone()).unwrap();
        cpu.load_weight("w16", wd16).unwrap();
        let got = b
            .get_floats(&b.rmsnorm_per_head(&tx, "w16", 1e-5, 16).unwrap())
            .unwrap();
        let exp = cpu
            .get_floats(&cpu.rmsnorm_per_head(&tx_cpu, "w16", 1e-5, 16).unwrap())
            .unwrap();
        assert!(
            maxdiff(&got, &exp) < 1e-5,
            "rmsnorm_per_head {}",
            maxdiff(&got, &exp)
        );
        assert_eq!(
            b.rmsnorm_per_head(&tx, "w16", 1e-5, 16).unwrap().shape(),
            &[5, 64]
        );
        let emb = rng_vec(4 * k, 11);
        let wed = WeightData::new(vec![4, k], QuantType::F32, f32_bytes(&emb)).unwrap();
        b.load_weight("emb", wed.clone()).unwrap();
        cpu.load_weight("emb", wed).unwrap();
        let got = b.get_floats(&b.embedding(&[1, 3], "emb").unwrap()).unwrap();
        let exp = cpu
            .get_floats(&cpu.embedding(&[1, 3], "emb").unwrap())
            .unwrap();
        assert!(maxdiff(&got, &exp) < 1e-6, "embedding");
        let got = b.get_floats(&b.gather_rows(&tx, &[3, 0]).unwrap()).unwrap();
        let exp = cpu
            .get_floats(&cpu.gather_rows(&tx_cpu, &[3, 0]).unwrap())
            .unwrap();
        assert!(maxdiff(&got, &exp) < 1e-6, "gather_rows");
    }

    #[test]
    fn matmul_kernels_match_cpu() {
        let (b, cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n) = (256usize, 512usize);
        let w = rng_vec(n * k, 4);
        let wd = WeightData::new(vec![n, k], QuantType::F32, f32_bytes(&w)).unwrap();
        b.load_weight("w", wd.clone()).unwrap();
        cpu.load_weight("w", wd).unwrap();
        for m in [1usize, 3, 4, 8, 33] {
            let x = rng_vec(m * k, 5);
            let t = up(&b, x.clone(), vec![m, k]);
            let t_cpu = TensorHandle::matrix(m, k, Arc::new(x));
            let got = b
                .get_floats(
                    &b.linear(&t, "w", KernelDispatchProfile::HighThroughputBatched)
                        .unwrap(),
                )
                .unwrap();
            let exp = cpu
                .get_floats(
                    &cpu.linear(&t_cpu, "w", KernelDispatchProfile::HighThroughputBatched)
                        .unwrap(),
                )
                .unwrap();
            let d = maxdiff(&got, &exp);
            assert!(d < 1e-3, "gemm m={m}: {d}");
        }
    }

    #[test]
    fn packed_gemv_matches_dequant() {
        let (b, cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n) = (512usize, 300usize);
        let f = rng_vec(n * k, 6);
        for (qt, q) in [
            (
                QuantType::Q8_0,
                gguf::dequant::quantize_row_q8_0 as fn(&[f32], &mut Vec<u8>),
            ),
            (QuantType::Q4_0, gguf::dequant::quantize_row_q4_0),
        ] {
            let mut packed = Vec::new();
            q(&f, &mut packed);
            let wd = WeightData::new(vec![n, k], qt, bytes::Bytes::from(packed)).unwrap();
            b.load_weight("w", wd.clone()).unwrap();
            cpu.load_weight("w", wd).unwrap();
            let x = rng_vec(k, 7);
            let t = up(&b, x.clone(), vec![1, k]);
            let t_cpu = TensorHandle::matrix(1, k, Arc::new(x));
            let got = b
                .get_floats(
                    &b.linear(&t, "w", KernelDispatchProfile::LowLatencySingle)
                        .unwrap(),
                )
                .unwrap();
            let exp = cpu
                .get_floats(
                    &cpu.linear(&t_cpu, "w", KernelDispatchProfile::LowLatencySingle)
                        .unwrap(),
                )
                .unwrap();
            let d = maxdiff(&got, &exp);
            assert!(d < 1e-3, "{qt}: {d}");
        }
    }

    #[test]
    fn q4k_paths_match_cpu() {
        let (b, cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (k, n) = (512usize, 64usize);
        // deterministic pseudo-random Q4_K blocks with finite scales
        let mut src = vec![0u8; n * (k / 256) * 144];
        let mut s = 7u64;
        for blk in src.chunks_mut(144) {
            for x in blk.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *x = (s >> 33) as u8;
            }
            blk[0] = 0x00;
            blk[1] = 0x3c;
            blk[2] = 0x00;
            blk[3] = 0x38;
        }
        let wd = WeightData::new(vec![n, k], QuantType::Q4K, bytes::Bytes::from(src)).unwrap();
        b.load_weight("w", wd.clone()).unwrap();
        cpu.load_weight("w", wd).unwrap();
        for m in [1usize, 3, 8] {
            let x = rng_vec(m * k, 7 + m as u64);
            let t = up(&b, x.clone(), vec![m, k]);
            let t_cpu = TensorHandle::matrix(m, k, Arc::new(x));
            let prof = if m <= 4 {
                KernelDispatchProfile::LowLatencySingle
            } else {
                KernelDispatchProfile::HighThroughputBatched
            };
            let got = b.get_floats(&b.linear(&t, "w", prof).unwrap()).unwrap();
            let exp = cpu
                .get_floats(&cpu.linear(&t_cpu, "w", prof).unwrap())
                .unwrap();
            // different accumulation order (tile GEMM vs AVX2 FMA): compare relatively
            let d = maxdiff(&got, &exp);
            let scale = exp.iter().fold(0f32, |a, v| a.max(v.abs())).max(1.0);
            assert!(d < 1e-4 * scale, "q4_k m={m}: {d} (scale {scale})");
        }
    }

    #[test]
    fn attention_matches_cpu() {
        let (b, cpu) = (backend(), backend_cpu::CpuBackend::default());
        let (bs, hd, n_kv, n_heads) = (2usize, 16usize, 2usize, 4usize);
        let (blocks, n_tokens) = (8usize, 5usize);
        b.allocate_kv_cache("l", blocks, bs, n_kv, hd).unwrap();
        cpu.allocate_kv_cache("l", blocks, bs, n_kv, hd).unwrap();
        let q = rng_vec(n_tokens * n_heads * hd, 8);
        let k = rng_vec(n_tokens * n_kv * hd, 9);
        let v = rng_vec(n_tokens * n_kv * hd, 10);
        let (tq, tk, tv) = (
            up(&b, q.clone(), vec![n_tokens, n_heads * hd]),
            up(&b, k.clone(), vec![n_tokens, n_kv * hd]),
            up(&b, v.clone(), vec![n_tokens, n_kv * hd]),
        );
        let (tq2, tk2, tv2) = (
            TensorHandle::matrix(n_tokens, n_heads * hd, Arc::new(q)),
            TensorHandle::matrix(n_tokens, n_kv * hd, Arc::new(k)),
            TensorHandle::matrix(n_tokens, n_kv * hd, Arc::new(v)),
        );
        // seq0: 3 new tokens (positions 3..6), seq1: 2 new tokens (positions 0..2)
        let (cu, lens, slots) = ([0i32, 3, 5], [6i32, 2], [1i32, 2, 5, 8, 9]);
        let tables = [0i32, 1, 2, 3, 4, 5, 6, 7, 0, 1, 0, 0, 0, 0, 0, 0];
        macro_rules! ctx {
            ($b:expr) => {
                ForwardContext {
                    profile: KernelDispatchProfile::HighThroughputBatched,
                    cu_seqlens_q: &cu,
                    slot_mapping: &slots,
                    seq_lens: &lens,
                    block_tables: &tables,
                    max_blocks_per_seq: 8,
                    max_seq_len: 6,
                    backend: $b,
                    seq_ids: &[1, 2],
                    history: &[],
                }
            };
        }
        let got = b
            .get_floats(&b.attention(&tq, &tk, &tv, "l", &ctx!(&b)).unwrap())
            .unwrap();
        let exp = cpu
            .get_floats(&cpu.attention(&tq2, &tk2, &tv2, "l", &ctx!(&cpu)).unwrap())
            .unwrap();
        let d = maxdiff(&got, &exp);
        assert!(d < 1e-5, "attention: {d}");
    }
}
