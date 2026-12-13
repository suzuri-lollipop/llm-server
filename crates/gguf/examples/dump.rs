//! GGUF metadata inspector (dev tool, like llama.cpp's `gguf` dump).
//!
//! `cargo run -p gguf --example dump -- <file.gguf> [--tensors]`
//!
//! Prints the key/value metadata in file order and, with `--tensors`, the
//! tensor directory (name, file dims, ggml type, bytes). Works on a
//! truncated file as long as the header fits, so it can inspect the first
//! megabytes of a large download.

use std::collections::HashMap;
use std::path::Path;

use gguf::{GgufFile, GgufValue};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let show_tensors = args.iter().any(|a| a == "--tensors");
    let Some(path) = args.iter().find(|a| !a.starts_with("--")) else {
        eprintln!("usage: dump <file.gguf> [--tensors] [--shards]");
        std::process::exit(2);
    };
    if args.iter().any(|a| a == "--shards") {
        let shards = gguf::file::open_shards(path).unwrap_or_else(|e| {
            eprintln!("{path}: open_shards: {e}");
            std::process::exit(1);
        });
        for s in &shards {
            println!(
                "{}: split {:?} tensors {} data_offset {}",
                s.path.display(),
                s.split(),
                s.tensors.len(),
                s.data_offset
            );
        }
        return;
    }
    let f = GgufFile::open(Path::new(path)).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1);
    });
    println!("path: {}", f.path.display());
    println!(
        "version: {}  alignment: {}  data_offset: {}",
        f.version, f.alignment, f.data_offset
    );
    println!(
        "tensors: {}  kv: {}",
        f.tensors.len(),
        f.metadata_order.len()
    );
    println!("--- metadata ---");
    // Duplicated keys: show each occurrence in file order is not preserved by
    // the HashMap, so print in `metadata_order` and count duplicates.
    let mut seen: HashMap<&str, usize> = HashMap::new();
    for k in &f.metadata_order {
        *seen.entry(k.as_str()).or_default() += 1;
    }
    for k in &f.metadata_order {
        let Some(v) = f.get(k) else { continue };
        let s = match v {
            GgufValue::Array(a) => {
                let head: Vec<String> = a.iter().take(8).map(|x| format!("{x:?}")).collect();
                let ell = if a.len() > 8 { ", ..." } else { "" };
                format!("[{}] len={}", head.join(", "), a.len()) + ell
            }
            other => format!("{other:?}"),
        };
        println!("{k} = {s}");
    }
    if show_tensors {
        println!("--- tensors ---");
        let mut by_type: HashMap<String, (usize, u64)> = HashMap::new();
        for t in &f.tensors {
            let e = by_type.entry(t.ggml_type.name()).or_default();
            e.0 += 1;
            e.1 += t.numel() as u64;
            println!(
                "{:60} dims={:?} type={}",
                t.name,
                t.dims,
                t.ggml_type.name()
            );
        }
        println!("--- tensor types (count, elements) ---");
        let mut v: Vec<_> = by_type.into_iter().collect();
        v.sort_by_key(|a| std::cmp::Reverse(a.1 .1));
        for (ty, (n, numel)) in v {
            println!("{ty:10} n={n:5} numel={numel}");
        }
    }
}
