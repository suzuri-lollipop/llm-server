//! Write synthetic `qwen4exp` variants for the CLI gates (`verify sched`,
//! `verify check`). `cargo run -p verify --example gen_qwen4 -- <out-dir>`
use verify::synthetic::{write_qwen4_with, Qwen4Shape};

fn real_dims(s: &mut Qwen4Shape) {
    s.n = 2048;
    s.hc_lr = 256;
    s.heads = 16;
    s.kv_heads = 2;
    s.dh = 256;
    s.h = 32;
    s.hk = Some(16);
    s.d_state = 128;
    s.experts = 256;
    s.ffn = 512;
    s.shexp = 512;
    s.vocab = 4096;
    s.ple_heads_per_ngram = 8;
    s.ple_dim = 128;
    s.ple_rows = 1024;
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/synthetic".into());
    std::fs::create_dir_all(&dir).unwrap();
    type Variant = (&'static str, fn(&mut Qwen4Shape), engine_core::QuantType);
    let variants: [Variant; 4] = [
        ("q4-default-f32", |_| {}, engine_core::QuantType::F32),
        (
            "q4-qsa-f32",
            |s| s.compress = 4,
            engine_core::QuantType::F32,
        ),
        ("q4-realdims-f32", real_dims, engine_core::QuantType::F32),
        ("q4-realdims-q8", real_dims, engine_core::QuantType::Q8_0),
    ];
    // bisect variants for the CUDA gate: all block weights zeroed except one side
    let bisect: [(&str, u8); 5] = [
        ("x-none", 16 + 1 + 2 + 4 + 8),
        ("x-dn", 16 + 1 + 4 + 8),
        ("x-gqa", 16 + 1 + 2 + 8),
        ("x-ple", 16 + 1 + 2 + 4),
        ("x-ffn", 16 + 2 + 4 + 8),
    ];
    for (name, mode) in bisect {
        let sh = Qwen4Shape {
            zero_mode: mode,
            ..Qwen4Shape::default()
        };
        let p = std::path::Path::new(&dir).join(format!("{name}.gguf"));
        write_qwen4_with(&p, &sh, engine_core::QuantType::F32, 7).unwrap();
    }
    for (name, tweak, ty) in variants {
        let mut sh = Qwen4Shape::default();
        tweak(&mut sh);
        let p = std::path::Path::new(&dir).join(format!("{name}.gguf"));
        write_qwen4_with(&p, &sh, ty, 7).unwrap();
        println!("{} {ty:?}", p.display());
    }
}
