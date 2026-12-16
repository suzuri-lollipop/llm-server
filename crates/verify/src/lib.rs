//! Numerical verification harness.
//!
//! The gate for every optimization (plan section 6): a change is only
//! acceptable when the maximum logit deviation against the FP32 reference
//! stays below the threshold for every step of a fixed token sequence.

pub mod synthetic;
pub mod synthetic_deepseek41;
pub mod synthetic_hy4;
pub mod traced;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use engine_core::{ComputeBackend, EngineConfig, Result, SequenceRequest, TensorHandle};
use engines::{HighThroughputEngine, LowLatencyEngine, SequenceState};

/// Difference between two sequences of logit rows.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LogitDiff {
    pub max_abs: f32,
    pub mean_abs: f32,
    /// `max |a - b| / max(|a|, |b|)` over positions where the reference is not tiny.
    pub max_rel: f32,
    pub argmax_mismatches: usize,
    pub rows: usize,
}

impl LogitDiff {
    pub fn passes(&self, max_abs: f32) -> bool {
        self.max_abs <= max_abs && self.argmax_mismatches == 0
    }
}

/// Compare `got` with `reference` row by row.
pub fn compare_logits(reference: &[Vec<f32>], got: &[Vec<f32>]) -> LogitDiff {
    let mut d = LogitDiff {
        rows: reference.len().min(got.len()),
        ..Default::default()
    };
    let mut sum = 0f64;
    let mut n = 0usize;
    for (r, g) in reference.iter().zip(got) {
        let (mut br, mut bg, mut vr, mut vg) =
            (0usize, 0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (i, (&a, &b)) in r.iter().zip(g).enumerate() {
            let diff = (a - b).abs();
            d.max_abs = d.max_abs.max(diff);
            sum += diff as f64;
            n += 1;
            let scale = a.abs().max(b.abs());
            if scale > 1e-3 {
                d.max_rel = d.max_rel.max(diff / scale);
            }
            if a > vr {
                vr = a;
                br = i;
            }
            if b > vg {
                vg = b;
                bg = i;
            }
        }
        // Only count an argmax mismatch when the reference's top-2 margin is
        // larger than the deviation itself (a decisive disagreement).
        if br != bg {
            let second = r
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != br)
                .map(|(_, v)| *v)
                .fold(f32::NEG_INFINITY, f32::max);
            if vr - second > d.max_abs {
                d.argmax_mismatches += 1;
            }
        }
    }
    d.mean_abs = if n > 0 {
        (sum / n as u64 as f64) as f32
    } else {
        0.0
    };
    d
}

/// A loaded model ready to be served by either engine.
pub struct LoadedModel {
    pub info: gguf::GgufModelInfo,
    pub model: Arc<dyn engine_core::CausalLM>,
    pub backend: Arc<dyn ComputeBackend>,
    pub num_weights: usize,
}

/// Load a GGUF file into a backend through the global model registry.
pub fn load_model(path: impl AsRef<Path>, backend: Arc<dyn ComputeBackend>) -> Result<LoadedModel> {
    models::install_global();
    let loader = gguf::GgufLoader::new(path.as_ref());
    let info = loader.inspect()?;
    let model = engine_core::registry::build_global(&info.config, "")?;
    let num_weights = loader.load(&info, backend.as_ref())?;
    Ok(LoadedModel {
        info,
        model,
        backend,
        num_weights,
    })
}

/// Convenience: CPU backend with default options.
pub fn cpu_backend() -> Arc<dyn engine_core::ComputeBackend> {
    Arc::new(backend_cpu::CpuBackend::default())
}

/// Run `steps` greedy steps from `tokens` on the low-latency engine and
/// return the logits of every step (first row = end of prompt).
pub fn low_latency_logits(
    loaded: &LoadedModel,
    tokens: &[u32],
    steps: usize,
    tune: impl FnOnce(&mut EngineConfig),
) -> Result<Vec<Vec<f32>>> {
    low_latency_logits_with(loaded, Arc::clone(&loaded.backend), tokens, steps, tune)
}

/// `low_latency_logits` through an explicit backend (e.g. a timing wrapper
/// around `loaded.backend`); the model's weights live in `loaded.backend`.
pub fn low_latency_logits_with(
    loaded: &LoadedModel,
    backend: Arc<dyn ComputeBackend>,
    tokens: &[u32],
    steps: usize,
    tune: impl FnOnce(&mut EngineConfig),
) -> Result<Vec<Vec<f32>>> {
    let mut config = loaded.info.config.clone();
    tune(&mut config);
    let mut engine = LowLatencyEngine::new(config, Arc::clone(&loaded.model), backend)?;
    let mut req = SequenceRequest::new(1, tokens.to_vec());
    let mut state = SequenceState::default();
    // the backend is shared with the throughput runs below: start and end
    // clean so request id 1 carries no recurrent state across harnesses
    engine.backend().reset_recurrent_state(req.request_id);
    engine.start_sequence(&mut req, &mut state)?;
    let mut rows = Vec::with_capacity(steps);
    for _ in 0..steps {
        engine.step_single(&mut req, &mut state)?;
        rows.push(logits_row(
            engine.backend(),
            engine.last_logits.as_ref().unwrap(),
            0,
        )?);
    }
    engine.backend().reset_recurrent_state(req.request_id);
    Ok(rows)
}

/// Borrow row `r` of a logits tensor.
pub fn logits_row(
    backend: &Arc<dyn ComputeBackend>,
    logits: &TensorHandle,
    r: usize,
) -> Result<Vec<f32>> {
    let all = backend.get_floats(logits)?;
    let cols = logits.shape().last().copied().unwrap_or(0);
    Ok(all[r * cols..(r + 1) * cols].to_vec())
}

/// High-throughput engine over a set of prompts, returning the logits of
/// every emitted token per request (ordered by emission).
pub fn throughput_logits(
    loaded: &LoadedModel,
    prompts: &[Vec<u32>],
    steps: usize,
    tune: impl FnOnce(&mut EngineConfig),
) -> Result<Vec<Vec<Vec<f32>>>> {
    let mut config = loaded.info.config.clone();
    tune(&mut config);
    let mut engine = HighThroughputEngine::new(
        config,
        Arc::clone(&loaded.model),
        Arc::clone(&loaded.backend),
    )?;
    for (i, p) in prompts.iter().enumerate() {
        // bound generation so every sequence terminates even without EOS
        let req = SequenceRequest::new(i as u64, p.clone())
            .with_sampling(engine_core::SamplingParams::greedy(steps));
        engine.enqueue(req)?;
    }
    let mut out: Vec<Vec<Vec<f32>>> = vec![Vec::new(); prompts.len()];
    // Enough iterations for the longest prompt (possibly one token per step)
    // plus the requested number of emitted tokens.
    let longest = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
    let max_iters = longest * 2 + steps * prompts.len() + 8;
    let mut iters = 0usize;
    while out.iter().any(|o| o.len() < steps) {
        iters += 1;
        if iters > max_iters {
            return Err(engine_core::EngineError::Verification(format!(
                "scheduler made no progress: emitted {:?} after {iters} steps",
                out.iter().map(|o| o.len()).collect::<Vec<_>>()
            )));
        }
        let ticket = match engine.submit_step()? {
            Some(t) => t,
            None => break,
        };
        let rows = engine.last_logits_rows.clone();
        let outputs = engine.collect_step(ticket)?;
        let logits = engine.last_logits.clone().unwrap();
        for (r, id) in rows.iter().enumerate() {
            if out[*id as usize].len() >= steps {
                continue;
            }
            if outputs.iter().any(|o| matches!(o, scheduler::StepOutput::Token { request_id, .. } | scheduler::StepOutput::Finished { request_id, .. } if request_id == id)) {
                out[*id as usize].push(logits_row(&loaded.backend, &logits, r)?);
            }
        }
    }
    if out.iter().any(|o| o.len() < steps) {
        return Err(engine_core::EngineError::Verification(format!(
            "sequences emitted {:?} tokens, expected {steps} each (preempted requests recompute; use more KV blocks)",
            out.iter().map(|o| o.len()).collect::<Vec<_>>()
        )));
    }
    Ok(out)
}

/// Reference logits from the llama.cpp oracle binary.
pub struct Oracle {
    pub binary: PathBuf,
    pub llama_cpp: PathBuf,
}

impl Oracle {
    pub fn new(llama_cpp: impl AsRef<Path>) -> Self {
        Self {
            binary: llama_cpp.as_ref().join("../oracle/llama_logits"),
            llama_cpp: llama_cpp.as_ref().to_path_buf(),
        }
    }

    pub fn available(&self) -> bool {
        self.binary.exists()
    }

    /// Compile the oracle against the reference build (CPU, single thread).
    pub fn build(&self) -> Result<()> {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle/llama_logits.c");
        let b = &self.llama_cpp;
        let status = Command::new("gcc")
            .args(["-O2", "-Wno-deprecated-declarations", "-o"])
            .arg(&self.binary)
            .arg(&src)
            .arg(format!("-I{}/include", b.display()))
            .arg(format!("-I{}/ggml/include", b.display()))
            .args(["-Wl,--start-group"])
            .arg(format!("{}/build/src/libllama.a", b.display()))
            .arg(format!("{}/build/ggml/src/libggml.a", b.display()))
            .arg(format!("{}/build/ggml/src/libggml-cpu.a", b.display()))
            .arg(format!("{}/build/ggml/src/libggml-base.a", b.display()))
            .args(["-Wl,--end-group", "-lm", "-lpthread", "-lstdc++", "-lgomp"])
            .status()?;
        if !status.success() {
            return Err(engine_core::EngineError::Verification(
                "oracle build failed".into(),
            ));
        }
        Ok(())
    }

    /// Run the oracle and return its logit rows. When `continuation` is
    /// given, the oracle is fed those tokens after the prompt (instead of its
    /// own greedy choice) so that both sides compute the same conditionals.
    pub fn run(&self, model: &Path, tokens: &[u32], steps: usize) -> Result<Vec<Vec<f32>>> {
        self.run_forced(model, tokens, steps, None)
    }

    pub fn run_forced(
        &self,
        model: &Path,
        tokens: &[u32],
        steps: usize,
        continuation: Option<&[u32]>,
    ) -> Result<Vec<Vec<f32>>> {
        if !self.available() {
            self.build()?;
        }
        // unique per call: tests run on parallel threads within one process
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let out_path =
            std::env::temp_dir().join(format!("oracle-{}-{call}.bin", std::process::id()));
        let mut cmd = Command::new(&self.binary);
        cmd.arg(model).arg(&out_path).arg(steps.to_string());
        if let Some(c) = continuation {
            let s = c
                .iter()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
                .join(",");
            cmd.env("LLAMA_ORACLE_FORCE", s);
        }
        for t in tokens {
            cmd.arg(t.to_string());
        }
        let output = cmd.output()?;
        let cols = model_vocab_size(model)?;
        if !output.status.success() {
            return Err(engine_core::EngineError::Verification(format!(
                "oracle failed: {}",
                String::from_utf8_lossy(&output.stderr)
            )));
        }
        let bytes = std::fs::read(&out_path)?;
        let _ = std::fs::remove_file(&out_path);
        Ok(chunks_of_f32(&bytes, cols))
    }
}

/// Vocabulary size recorded in a GGUF file.
pub fn model_vocab_size(model: &Path) -> Result<usize> {
    let f = gguf::GgufFile::open(model)?;
    Ok(gguf::read_model_config(&f)?.vocab_size)
}

/// Split a little-endian f32 dump into rows of `cols` values.
pub fn chunks_of_f32(bytes: &[u8], cols: usize) -> Vec<Vec<f32>> {
    let floats: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    floats.chunks(cols.max(1)).map(|c| c.to_vec()).collect()
}

/// Default absolute tolerance for an FP32-vs-FP32 comparison (summation order
/// and FMA contraction only).
pub const FP32_TOLERANCE: f32 = 2e-3;
/// Tolerance when one side dequantizes block-quantized weights in a different
/// order (the weights themselves are identical).
pub const PACKED_TOLERANCE: f32 = 5e-3;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_detects_argmax_mismatch() {
        let r = vec![vec![1.0, 2.0, 3.0]];
        let g = vec![vec![1.0, 2.1, 3.05]];
        let d = compare_logits(&r, &g);
        assert!((d.max_abs - 0.1).abs() < 1e-6);
        assert_eq!(d.argmax_mismatches, 0);
        // decisive: the reference's top-2 margin (1.0) exceeds the deviation
        let g2 = vec![vec![1.0, 2.5, 2.4]];
        assert_eq!(compare_logits(&r, &g2).argmax_mismatches, 1);
        // near tie: the deviation is larger than the margin, so not decisive
        let r3 = vec![vec![1.0, 2.9999, 3.0]];
        let g3 = vec![vec![1.0, 3.0001, 3.0]];
        assert_eq!(compare_logits(&r3, &g3).argmax_mismatches, 0);
    }
}
