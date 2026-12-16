//! Every dequantizer is checked against ggml's own `dequantize_row_*` on
//! pseudo-random blocks (the reference binary lives in the git-ignored
//! `refs/` directory; the test is skipped when it is absent).

use std::io::Write;
use std::process::{Command, Stdio};

use engine_core::QuantType;
use gguf::GgmlType;

struct Case {
    qt: QuantType,
    ggml_id: u32,
    /// Byte offsets of f16 scale fields inside a block (kept finite).
    f16_at: &'static [usize],
}

const CASES: &[Case] = &[
    Case {
        qt: QuantType::Fp16,
        ggml_id: 1,
        f16_at: &[],
    },
    Case {
        qt: QuantType::Bf16,
        ggml_id: 30,
        f16_at: &[],
    },
    Case {
        qt: QuantType::Q4_0,
        ggml_id: 2,
        f16_at: &[0],
    },
    Case {
        qt: QuantType::Q4_1,
        ggml_id: 3,
        f16_at: &[0, 2],
    },
    Case {
        qt: QuantType::Q5_0,
        ggml_id: 6,
        f16_at: &[0],
    },
    Case {
        qt: QuantType::Q5_1,
        ggml_id: 7,
        f16_at: &[0, 2],
    },
    Case {
        qt: QuantType::Q8_0,
        ggml_id: 8,
        f16_at: &[0],
    },
    Case {
        qt: QuantType::Q2K,
        ggml_id: 10,
        f16_at: &[80, 82],
    },
    Case {
        qt: QuantType::Q3K,
        ggml_id: 11,
        f16_at: &[108],
    },
    Case {
        qt: QuantType::Q4K,
        ggml_id: 12,
        f16_at: &[0, 2],
    },
    Case {
        qt: QuantType::Q5K,
        ggml_id: 13,
        f16_at: &[0, 2],
    },
    Case {
        qt: QuantType::Q6K,
        ggml_id: 14,
        f16_at: &[208],
    },
    Case {
        qt: QuantType::Mxfp4,
        ggml_id: 39,
        f16_at: &[],
    },
    Case {
        qt: QuantType::Nvfp4,
        ggml_id: 40,
        f16_at: &[],
    },
    Case {
        qt: QuantType::E4M3,
        ggml_id: 43,
        f16_at: &[],
    },
    Case {
        qt: QuantType::Iq4Nl,
        ggml_id: 20,
        f16_at: &[0],
    },
    Case {
        qt: QuantType::Iq3S,
        ggml_id: 21,
        f16_at: &[0],
    },
    Case {
        qt: QuantType::Iq3Xxs,
        ggml_id: 18,
        f16_at: &[0],
    },
    Case {
        qt: QuantType::Iq2S,
        ggml_id: 22,
        f16_at: &[0],
    },
    Case {
        qt: QuantType::Iq2Xs,
        ggml_id: 17,
        f16_at: &[0],
    },
    Case {
        qt: QuantType::Iq2Xxs,
        ggml_id: 16,
        f16_at: &[0],
    },
    Case {
        qt: QuantType::Iq1S,
        ggml_id: 19,
        f16_at: &[0],
    },
    Case {
        qt: QuantType::Iq1M,
        ggml_id: 29,
        f16_at: &[],
    },
];

fn oracle() -> Option<std::path::PathBuf> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refs/oracle/ggml_dequant");
    p.exists().then_some(p)
}

fn random_blocks(n_bytes: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut v = vec![0u8; n_bytes];
    for b in v.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s >> 24) as u8;
    }
    v
}

#[test]
fn dequantizers_match_ggml() {
    let Some(oracle) = oracle() else {
        eprintln!("skipping: refs/oracle/ggml_dequant not built");
        return;
    };
    for (i, c) in CASES.iter().enumerate() {
        let bpb = c.qt.bytes_per_block().unwrap();
        let n_blocks = 16;
        let mut bytes = random_blocks(bpb * n_chunks(c.qt) * n_blocks, 0x1234 + i as u64);
        // f32/f16/bf16 blocks are 1 element wide: random f16 patterns may be
        // inf/nan, which compare unequal; restrict the exponent to finite values.
        match c.qt {
            QuantType::Fp16 => bytes.chunks_mut(2).for_each(|b| b[1] &= 0x7b),
            QuantType::Bf16 => bytes.chunks_mut(2).for_each(|b| b[1] &= 0x7f),
            // E4M3: 0x7F / 0xFF are NaN, which never compares equal
            QuantType::E4M3 => bytes.iter_mut().for_each(|b| {
                if *b & 0x7f == 0x7f {
                    *b &= !0x80;
                    *b ^= 1;
                }
            }),
            // IQ1_M packs the top nibble of its FP16 scale `d` into the top
            // nibble of `scales[3]` (bytes 54..55); keep exponent <= 30 finite.
            QuantType::Iq1M => {
                for blk in bytes.chunks_mut(bpb) {
                    if (blk[55] & 0x70) == 0x70 {
                        blk[55] &= !0x10;
                    }
                }
            }
            _ => {}
        }
        let blocks = bytes.chunks_mut(bpb);
        for b in blocks {
            for &o in c.f16_at {
                // keep exponent <= 30 (finite)
                if (b[o + 1] >> 2) & 0x1f == 0x1f {
                    b[o + 1] = (b[o + 1] & 0x03) | (30 << 2);
                }
            }
        }
        let n = bytes.len() / bpb * c.qt.block_size();
        let mut mine = vec![0f32; n];
        gguf::dequant::dequantize_into(c.qt, &bytes, &mut mine).unwrap();
        let mut child = Command::new(&oracle)
            .arg(c.ggml_id.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn oracle");
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "{:?}: oracle failed: {}",
            c.qt,
            String::from_utf8_lossy(&out.stderr)
        );
        let theirs: Vec<f32> = out
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(theirs.len(), n, "{:?}: length", c.qt);
        let mut max = 0f32;
        for (a, b) in mine.iter().zip(&theirs) {
            let d = (a - b).abs();
            let scale = a.abs().max(b.abs()).max(1.0);
            max = max.max(d / scale);
        }
        assert!(max < 2e-4, "{:?}: max relative deviation {max:e}", c.qt);
        eprintln!("{:?}: ok (max rel {max:e})", c.qt);
    }
}

/// f32/f16/bf16 use 1-element "blocks": generate a reasonable number of them.
fn n_chunks(qt: QuantType) -> usize {
    if qt.block_size() == 1 {
        512
    } else {
        1
    }
}

#[test]
fn ggml_type_ids_roundtrip() {
    for c in CASES {
        assert_eq!(
            GgmlType::from_u32(c.ggml_id).quant_type(),
            Some(c.qt),
            "{:?}",
            c.qt
        );
    }
}
