//! GEMV throughput micro-benchmark: one random Q8_0 matrix through the
//! backend's `linear` vs the same matrix dequantized to F32.
//! `cargo run --release -p backend-cpu --example gbench -- [rows] [cols] [iters]`
use std::sync::Arc;
use std::time::Instant;

use backend_cpu::{CpuBackend, CpuBackendOptions as CpuOptions, WeightStorage};
use engine_core::ComputeBackend;

/// `blocks` Q8_0 blocks with scale 1.0 and int8 in [-127, 127].
fn q8_0_bytes(blocks: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(blocks * 34);
    for b in 0..blocks {
        v.extend_from_slice(&[0x00, 0x3C]);
        for i in 0..32 {
            v.push(((b * 31 + i * 7) % 255 - 127) as i8 as u8);
        }
    }
    v
}

fn main() {
    let rows: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(8192);
    let cols: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048);
    let iters: usize = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let threads: usize = std::env::args()
        .nth(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if std::env::args().any(|a| a == "--cores") {
        let _ = CpuBackend::new(CpuOptions::default());
        println!(
            "physical_cores() = {} rayon current num_threads = {}",
            backend_cpu::physical_cores(),
            rayon::current_num_threads()
        );
        return;
    }
    if std::env::args().any(|a| a == "--single") {
        single_thread(cols, 20000);
        return;
    }
    let x = engine_core::TensorHandle::matrix(
        1,
        cols,
        Arc::new(
            (0..cols)
                .map(|i| (i as f32 % 7.0) * 0.01)
                .collect::<Vec<f32>>(),
        ),
    );
    for storage in [WeightStorage::Auto, WeightStorage::AlwaysF32] {
        let be = CpuBackend::new(CpuOptions {
            storage,
            threads,
            ..CpuOptions::default()
        });
        let raw: Vec<u8> = q8_0_bytes(rows * cols / 32);
        be.load_weight(
            "w",
            engine_core::WeightData::new(
                vec![rows, cols],
                engine_core::QuantType::Q8_0,
                bytes::Bytes::from(raw),
            )
            .unwrap(),
        )
        .unwrap();
        be.finish_loading().unwrap();
        let _ = be
            .linear(
                &x,
                "w",
                engine_core::KernelDispatchProfile::LowLatencySingle,
            )
            .unwrap();
        let t0 = Instant::now();
        let mut acc = 0f32;
        for _ in 0..iters {
            let y = be
                .linear(
                    &x,
                    "w",
                    engine_core::KernelDispatchProfile::LowLatencySingle,
                )
                .unwrap();
            acc += be.get_floats(&y).unwrap()[0];
        }
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        let bytes = if storage == WeightStorage::AlwaysF32 {
            rows * cols * 4
        } else {
            rows * cols * 34 / 32
        } as f64;
        println!(
            "{storage:?}: [{rows}x{cols}] threads={threads} {:.3} ms per GEMV, {:.1} GB/s (acc {acc:.3})",
            dt * 1e3,
            bytes / dt / 1e9
        );
    }
}

/// Single-thread kernel throughput: one Q8_0 row of `cols` elements, repeated.
#[allow(dead_code)]
fn single_thread(cols: usize, iters: usize) {
    let raw: Vec<u8> = q8_0_bytes(cols / 32);
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 % 7.0) * 0.01).collect();
    let mut acc = 0f32;
    let t0 = Instant::now();
    for _ in 0..iters {
        unsafe { acc += kernels_c::gemv_q8_0_avx2(&raw, &x) };
    }
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    println!(
        "single thread Q8_0 row {cols}: {:.0} ns/row = {:.1} G elem/s (acc {acc:.3})",
        dt * 1e9,
        cols as f64 / dt / 1e9
    );
}
