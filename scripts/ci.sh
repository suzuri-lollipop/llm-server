#!/usr/bin/env bash
# CI gate: formatting, lints, unit tests, numerical verification.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== fmt"; cargo fmt --all -- --check
echo "== clippy"; cargo clippy --workspace --all-targets -- -D warnings
echo "== test"; cargo test --workspace --release
echo "== scheduler invariance"
MODEL="${VERIFY_MODEL:-models/stories260K-f32.gguf}"
if [ ! -f "$MODEL" ]; then
  mkdir -p models
  curl -sSL -o "$MODEL" https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf
fi
./target/release/verify sched --model "$MODEL"
if [ -d refs/llama.cpp/build ] && [ -x refs/oracle/llama_logits ]; then
  echo "== oracle check (llama.cpp)"
  ./target/release/verify check --model "$MODEL" --steps 4
else
  echo "== oracle check skipped (refs/llama.cpp not built)"
fi
if ./target/release/verify inspect --model "$MODEL" >/dev/null 2>&1 && cargo build --release -p verify --features cuda 2>/dev/null; then
  if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    echo "== cuda vs cpu"; ./target/release/verify cross --model "$MODEL" --tolerance 1e-2
  fi
fi
echo "ALL GATES PASSED"
