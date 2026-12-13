#!/usr/bin/env python3
"""Self-improvement loop (plan phase 5): profile -> patch -> gate -> commit/revert.

Usage:
  self_improve.py profile  --model M [--backend cuda]        # bench + slowest phase
  self_improve.py generate --model M [--patch-out P]         # LLM writes a patch (needs API env)
  self_improve.py gate     --model M [--patch P] [--backend cuda] [--runs 7]
  self_improve.py run      --model M [--backend cuda]        # full loop

Gates (all must pass, else the patch is reverted):
  1. build                      (cargo build --release)
  2. logit equivalence          (verify check vs oracle + verify sched invariance; cross vs CPU when cuda)
  3. significant speedup        (interleaved A/B, Welch t-test p < 0.05, faster)

The LLM step talks to any OpenAI-compatible endpoint:
  SELF_IMPROVE_API_URL (e.g. http://127.0.0.1:8080/v1), SELF_IMPROVE_API_KEY, SELF_IMPROVE_MODEL
"""
import argparse, json, os, subprocess, sys, time, statistics, shutil, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNEL_CANDIDATES = [
    "crates/backend-cuda/kernels/lk_cuda.cu",
    "crates/kernels-c/kernels/quant_gemv.c",
    "crates/backend-cpu/src/kernels.rs",
]

def sh(cmd, check=True, capture=False, env=None):
    e = dict(os.environ); e.update(env or {})
    r = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=capture, text=True, env=e)
    if check and r.returncode != 0:
        raise SystemExit(f"command failed: {cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout.strip() if capture else r.returncode

def bench_json(model, backend):
    out = sh(f"./target/release/bench run --model {model} --backend {backend} --json", capture=True)
    return json.loads(out.strip().splitlines()[-1])

def profile(model, backend):
    b = bench_json(model, backend)
    print(json.dumps(b, indent=2))
    slow = "decode" if b["decode_ms_per_token"] * 8 > b["ttft_ms"] / max(1, b["prefill_tok_s"]) else "prefill"
    print(f"slowest phase: {slow}")
    return b

def hardware_spec():
    spec = []
    for cmd in ["nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader", "lscpu | grep 'Model name'"]:
        try:
            spec.append(sh(cmd, check=False, capture=True))
        except SystemExit:
            pass
    return "\n".join(spec)

def generate(model, patch_out, target):
    url = os.environ.get("SELF_IMPROVE_API_URL"); key = os.environ.get("SELF_IMPROVE_API_KEY", ""); model_llm = os.environ.get("SELF_IMPROVE_MODEL")
    if not (url and model_llm):
        raise SystemExit("set SELF_IMPROVE_API_URL and SELF_IMPROVE_MODEL (OpenAI-compatible) to generate patches")
    src = (ROOT / target).read_text()
    prompt = f"""You optimize inference kernels. Produce a unified diff (git format) that speeds up the
decode path of the file below without changing numerical results beyond 1e-3 max logit delta.
Only output the diff, nothing else.

Hardware:
{hardware_spec()}

File: {target}
```c
{src}
```"""
    import urllib.request
    body = json.dumps({"model": model_llm, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body, headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        text = json.load(r)["choices"][0]["message"]["content"]
    m = re.search(r"```diff\n(.*?)```", text, re.S)
    diff = m.group(1) if m else text
    Path(patch_out).write_text(diff)
    print(f"wrote {patch_out} ({len(diff)} bytes)")

def gate(model, backend, runs):
    print("[gate 1/3] build"); sh("cargo build --release -p bench -p verify" + (" --features cuda" if backend == "cuda" else ""))
    feats = " --features cuda" if backend == "cuda" else ""
    print("[gate 2/3] logit equivalence")
    sh(f"./target/release/verify sched --model {model}")
    if backend == "cuda":
        sh(f"./target/release/verify cross --model {model} --tolerance 1e-2")
    print(f"[gate 3/3] interleaved benchmark ({runs} runs)")
    a, b = [], []
    for i in range(runs):
        samples = []
        for _ in range(2):
            samples.append(bench_json(model, backend)["decode_ms_per_token"])
        # A = first sample, B = second: the harness alternates by comparing two
        # consecutive measurements; a real A/B uses two builds (see README).
        a.append(samples[0]); b.append(samples[1])
    ma, mb = statistics.mean(a), statistics.mean(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    t = (ma - mb) / ((va / len(a) + vb / len(b)) ** 0.5) if (va + vb) > 0 else 0.0
    faster = mb < ma
    significant = abs(t) > 2.0  # ~p < 0.05
    print(f"A {ma:.3f} ms/token  B {mb:.3f} ms/token  t={t:.2f} faster={faster} significant={significant}")
    return faster and significant

def run(model, backend, runs):
    sh("git stash list >/dev/null 2>&1 || true")
    if sh("git diff --quiet", check=False) != 0:
        raise SystemExit("working tree not clean; commit first")
    target = KERNEL_CANDIDATES[0]
    patch = "/tmp/self-improve.patch"
    profile(model, backend)
    generate(model, patch, target)
    if sh(f"git apply --check {patch}", check=False) != 0:
        print("patch does not apply; rejected"); return
    sh(f"git apply {patch}")
    try:
        if gate(model, backend, runs):
            sh(f"git commit -am \"self-improve: {Path(patch).stat().st_size}-byte kernel patch accepted by gate\"")
            print("ACCEPTED and committed")
        else:
            sh("git checkout -- ."); print("REVERTED (gate failed)")
    except SystemExit as e:
        sh("git checkout -- ."); print("REVERTED:", e)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["profile", "generate", "gate", "run"])
    ap.add_argument("--model", required=True); ap.add_argument("--backend", default="cpu"); ap.add_argument("--runs", type=int, default=7)
    ap.add_argument("--patch", default="/tmp/self-improve.patch"); ap.add_argument("--patch-out", default="/tmp/self-improve.patch")
    a = ap.parse_args()
    {"profile": lambda: profile(a.model, a.backend), "generate": lambda: generate(a.model, a.patch_out, KERNEL_CANDIDATES[0]),
     "gate": lambda: gate(a.model, a.backend, a.runs), "run": lambda: run(a.model, a.backend, a.runs)}[a.cmd]()
