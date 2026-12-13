//! Tokenizer oracle counterpart: tokenize each line of stdin and print the
//! token ids (no BOS), for comparison with `tools/oracle/llama_tokenize.c`.
//!
//! `cargo run -p llm-tokenizer --example tokenize -- <model.gguf> < in.txt`

use std::io::{BufRead, BufReader};
use std::path::Path;

fn main() {
    let Some(model) = std::env::args().nth(1) else {
        eprintln!("usage: tokenize <model.gguf>");
        std::process::exit(2);
    };
    let shards = gguf::file::open_shards(Path::new(&model)).expect("open gguf");
    let meta = gguf::read_tokenizer_meta(&shards[0]);
    if std::env::args().any(|a| a == "--template") {
        if let Some(t) = &meta.chat_template {
            std::fs::write("models/inspect/chat_template.jinja", t).expect("write template");
        }
        return;
    }
    let tok = llm_tokenizer::Tokenizer::from_gguf(&meta, "model").expect("tokenizer");
    let mut out = String::new();
    for line in BufReader::new(std::io::stdin()).lines() {
        let line = line.expect("stdin");
        let line = line.strip_suffix('\n').unwrap_or(&line);
        let ids = tok.encode(line, false).expect("encode");
        out.clear();
        for (i, id) in ids.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(&id.to_string());
        }
        println!("{out}");
    }
}
