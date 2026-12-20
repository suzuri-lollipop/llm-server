#!/usr/bin/env bash
# CI gate: formatting, lints, unit tests, numerical verification.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -x /usr/local/cuda/bin/nvcc ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi

MODEL="${VERIFY_MODEL:-models/stories260K-f32.gguf}"
if [ ! -f "$MODEL" ]; then
  mkdir -p "$(dirname "$MODEL")"
  curl -sSL -o "$MODEL" https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf
fi
export VERIFY_MODEL="$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")"

echo "== fmt"; cargo fmt --all -- --check
echo "== clippy"; cargo clippy --workspace --all-targets -- -D warnings
if command -v nvcc >/dev/null 2>&1; then
  echo "== clippy (cuda)"; cargo clippy --workspace --all-targets --features cuda -- -D warnings
  echo "== check (LK_CUDA_DISABLE=1)"; LK_CUDA_DISABLE=1 cargo check -p backend-cuda
fi

echo "== test"; cargo test --workspace --release
echo "== scheduler invariance"
./target/release/verify sched --model "$MODEL" --tolerance 0
if [ -d refs/llama.cpp/build ] && [ -x refs/oracle/llama_logits ]; then
  echo "== oracle check (llama.cpp)"
  ./target/release/verify check --model "$MODEL" --steps 4
else
  echo "== oracle check skipped (refs/llama.cpp not built)"
fi
if command -v nvcc >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  echo "== test (cuda)"
  cargo test -p verify -p server -p bench --release --features cuda
  echo "== build verify (cuda)"
  cargo build --release -p verify --features cuda
  echo "== cuda vs cpu"
  ./target/release/verify cross --model "$MODEL" --tolerance 1e-2
fi
echo "ALL GATES PASSED"
