//! Teacher-forced logits of a Hy4-flash pack, to score this engine against
//! another engine on the same weights (Basalt's `/v1/chat/completions`
//! answers `logprobs` with `top_logprobs`).
//!
//! Text mode (every prefix of a text is one request; the radix cache shares
//! the previous prefix's blocks, so each position costs one forward):
//! `hy4_logits PACK TEXT_FILE START COUNT`
//!
//! Chat mode (the generated tokens of a Basalt logprobs reply are forced
//! after the rendered chat prompt):
//! `hy4_logits PACK --chat USER_TEXT GEN_JSON`
//!
//! Prints one JSON line per position: `{"pos": p, "prefix": ..., "top":
//! [[token, logprob], ...]}`.

use std::sync::Arc;

use engine_core::{EngineConfig, SamplingParams, SequenceRequest};
use engines::HighThroughputEngine;
use llm_tokenizer::ChatMessage;

const TOPK: usize = 10;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    models::install_global();
    // `hy4_logits --write FILE` writes the synthetic oracle model (F32)
    if args.get(1).map(String::as_str) == Some("--write") {
        verify::synthetic_hy4::write_hy4(
            &args[2],
            &verify::synthetic_hy4::Hy4Shape::default(),
            engine_core::QuantType::F32,
            7,
        )?;
        return Ok(());
    }
    let pack = basalt::Pack::open(&args[1])?;
    let tokenizer = llm_tokenizer::Tokenizer::from_gguf(&pack.tokenizer_meta()?, &args[1])?;
    let (tokens, start, count): (Vec<u32>, usize, usize) =
        if args.get(2).map(String::as_str) == Some("--chat") {
            let user = &args[3];
            let gen: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&args[4])?)?;
            let lp = gen["choices"][0]["logprobs"].clone();
            let mut forced: Vec<String> = Vec::new();
            for part in ["reasoning_content", "content"] {
                if let Some(items) = lp.get(part).and_then(|v| v.as_array()) {
                    for it in items {
                        forced.push(it["token"].as_str().unwrap_or("").to_string());
                    }
                }
            }
            let prompt = tokenizer.apply_chat_template(
                &[ChatMessage {
                    role: "user".into(),
                    content: serde_json::Value::String(user.clone()),
                    reasoning_content: None,
                }],
                true,
            )?;
            let mut tokens = tokenizer.encode(&prompt, false)?;
            let start = tokens.len();
            for t in &forced {
                let ids = tokenizer.encode(t, false)?;
                anyhow::ensure!(ids.len() == 1, "generated token {t:?} is {} ids", ids.len());
                tokens.push(ids[0]);
            }
            (tokens, start, forced.len())
        } else {
            let text = std::fs::read_to_string(&args[2])?;
            let tokens = tokenizer.encode(&text, false)?;
            let (start, count) = (args[3].parse::<usize>()?, args[4].parse::<usize>()?);
            anyhow::ensure!(
                start + count < tokens.len(),
                "text has {} tokens",
                tokens.len()
            );
            (tokens, start, count)
        };
    let backend: Arc<dyn engine_core::ComputeBackend> =
        Arc::new(backend_cpu::CpuBackend::default());
    let mut config: EngineConfig = pack.config()?;
    config.scheduler.num_kv_blocks = (tokens.len() + 64).div_ceil(config.scheduler.block_size) + 16;
    config.scheduler.context_len = config.scheduler.num_kv_blocks * config.scheduler.block_size;
    let model = engine_core::registry::build_global(&config, "")?;
    pack.load_weights(backend.as_ref())?;
    let mut engine = HighThroughputEngine::new(config, model, Arc::clone(&backend))?;
    for i in start..start + count {
        // every prefix is one request that generates one token
        let req = SequenceRequest::new(i as u64, tokens[..=i].to_vec())
            .with_sampling(SamplingParams::greedy(1));
        engine.enqueue(req)?;
        loop {
            let Some(t) = engine.submit_step()? else {
                break;
            };
            let rows = engine.last_logits_rows.clone();
            let out = engine.collect_step(t)?;
            let Some(r) = rows.iter().position(|&id| id == i as u64) else {
                continue;
            };
            if out.iter().any(|o| matches!(o, scheduler::StepOutput::Token { request_id, .. } | scheduler::StepOutput::Finished { request_id, .. } if *request_id == i as u64)) {
                let row = verify::logits_row(&backend, engine.last_logits.as_ref().unwrap(), r)?;
                let logp = log_softmax(&row);
                let mut top: Vec<(u32, f32)> = logp.iter().enumerate().map(|(id, &v)| (id as u32, v)).collect();
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                top.truncate(TOPK);
                let items: Vec<String> = top
                    .iter()
                    .map(|(id, lp)| {
                        let s = tokenizer.decode(&[*id], false).unwrap_or_default();
                        format!("{}{}", json_str(&s), json_tail(*lp))
                    })
                    .collect();
                let forced = tokenizer.decode(&tokens[i..=i], false).unwrap_or_default();
                println!(
                    "{{\"pos\": {i}, \"forced\": {}, \"top\": [{}]}}",
                    json_str(&forced),
                    items.join(", ")
                );
                break;
            }
        }
    }
    Ok(())
}

/// `"token", logprob` as two JSON values.
fn json_tail(lp: f32) -> String {
    format!(", {lp:.4}")
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn log_softmax(x: &[f32]) -> Vec<f32> {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let s: f32 = x.iter().map(|v| (v - m).exp()).sum();
    let l = s.ln();
    x.iter().map(|v| v - m - l).collect()
}
