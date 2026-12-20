#!/usr/bin/env python3
"""Self-improvement loop (plan phase 5): profile -> patch -> gate -> commit/revert.

Usage:
  self_improve.py profile  --model M [--backend cuda]        # bench + slowest phase
  self_improve.py generate --model M [--backend cuda] [--patch-out P]
  self_improve.py gate     --model M [--patch P] [--backend cuda] [--runs 7]
  self_improve.py run      --model M [--backend cuda]        # full loop

Gates (all must pass, else the patch is reverted):
  1. build                      (cargo build --release)
  2. logit equivalence          (verify sched --tolerance 0; verify check vs oracle; cross vs CPU when cuda)
  3. significant speedup        (interleaved baseline vs patched A/B, Welch t-test p < 0.05, faster)

The LLM step talks to any OpenAI-compatible endpoint:
  SELF_IMPROVE_API_URL (e.g. http://127.0.0.1:8080/v1), SELF_IMPROVE_API_KEY, SELF_IMPROVE_MODEL
"""
import argparse, json, os, re, shutil, statistics, subprocess, tempfile, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNEL_CANDIDATES = {
    "cuda": [
        "crates/backend-cuda/kernels/lk_cuda.cu",
        "crates/backend-cuda/src/moe.rs",
    ],
    "cpu": [
        "crates/kernels-c/kernels/quant_gemv.c",
        "crates/backend-cpu/src/lib.rs",
    ],
}


def sh(cmd, check=True, capture=False, env=None):
    e = dict(os.environ)
    e.update(env or {})
    r = subprocess.run(cmd, shell=False, cwd=ROOT, capture_output=capture, text=True, env=e)
    if check and r.returncode != 0:
        raise SystemExit(f"command failed: {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout.strip() if capture else r.returncode


def build_targets(backend):
    cmd = ["cargo", "build", "--release", "-p", "bench", "-p", "verify"]
    if backend == "cuda":
        cmd.extend(["--features", "cuda"])
    sh(cmd)


def bench_json(bench_bin, model, backend):
    out = sh(
        [str(bench_bin), "run", "--model", model, "--backend", backend, "--json"],
        capture=True,
    )
    return json.loads(out.strip().splitlines()[-1])


def profile(model, backend):
    build_targets(backend)
    b = bench_json(ROOT / "target/release/bench", model, backend)
    print(json.dumps(b, indent=2))
    # Estimate 64 decode tokens vs prompt TTFT on matching ms scale.
    slow = "decode" if b["decode_ms_per_token"] * 64 > b["ttft_ms"] else "prefill"
    print(f"slowest phase: {slow}")
    return b


def hardware_spec():
    spec = []
    out_gpu = sh(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
        check=False,
        capture=True,
    )
    if isinstance(out_gpu, str) and out_gpu:
        spec.append(out_gpu)
    out_cpu = sh(["lscpu"], check=False, capture=True)
    if isinstance(out_cpu, str):
        for line in out_cpu.splitlines():
            if "Model name" in line:
                spec.append(line.strip())
                break
    return "\n".join(spec)


def generate(model, patch_out, target):
    url = os.environ.get("SELF_IMPROVE_API_URL")
    key = os.environ.get("SELF_IMPROVE_API_KEY", "")
    model_llm = os.environ.get("SELF_IMPROVE_MODEL")
    if not (url and model_llm):
        raise SystemExit(
            "set SELF_IMPROVE_API_URL and SELF_IMPROVE_MODEL (OpenAI-compatible) to generate patches"
        )
    src = (ROOT / target).read_text()
    prompt = f"""You optimize inference kernels. Produce a unified diff (git format) that speeds up the
decode path of the file below without changing numerical results beyond 1e-3 max logit delta.
Only output the diff, nothing else.

Hardware:
{hardware_spec()}

File: {target}
```
{src}
```"""
    body = json.dumps(
        {
            "model": model_llm,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
    ).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        text = json.load(r)["choices"][0]["message"]["content"]
    m = re.search(r"```diff\n(.*?)```", text, re.S)
    diff = m.group(1) if m else text
    Path(patch_out).write_text(diff)
    print(f"wrote {patch_out} ({len(diff)} bytes)")


def run_gates(model, backend, runs, baseline_bin):
    print("[gate 1/3] build")
    build_targets(backend)
    print("[gate 2/3] logit equivalence")
    sh([str(ROOT / "target/release/verify"), "sched", "--model", model, "--tolerance", "0"])
    if (ROOT / "refs/oracle/llama_logits").exists():
        sh([str(ROOT / "target/release/verify"), "check", "--model", model, "--backend", backend])
    if backend == "cuda":
        sh([str(ROOT / "target/release/verify"), "cross", "--model", model, "--tolerance", "1e-2"])

    print(f"[gate 3/3] interleaved benchmark ({runs} runs)")
    candidate_bin = ROOT / "target/release/bench"
    # Warmup both binaries once
    bench_json(baseline_bin, model, backend)
    bench_json(candidate_bin, model, backend)
    a, b = [], []
    for i in range(runs):
        if i % 2 == 0:
            sa = bench_json(baseline_bin, model, backend)["decode_ms_per_token"]
            sb = bench_json(candidate_bin, model, backend)["decode_ms_per_token"]
        else:
            sb = bench_json(candidate_bin, model, backend)["decode_ms_per_token"]
            sa = bench_json(baseline_bin, model, backend)["decode_ms_per_token"]
        a.append(sa)
        b.append(sb)
    ma, mb = statistics.mean(a), statistics.mean(b)
    if len(a) < 2 or len(b) < 2:
        print(f"A {ma:.3f} ms/token  B {mb:.3f} ms/token  insufficient runs ({runs})")
        return False
    va, vb = statistics.variance(a), statistics.variance(b)
    se2 = va / len(a) + vb / len(b)
    t = (ma - mb) / (se2 ** 0.5) if se2 > 0 else 0.0
    faster = mb < ma
    significant = abs(t) > 2.0  # ~p < 0.05
    print(
        f"A {ma:.3f} ms/token  B {mb:.3f} ms/token  t={t:.2f} faster={faster} significant={significant}"
    )
    return faster and significant


def stage_baseline_and_apply(backend, patch_path):
    if sh(["git", "diff", "--quiet"], check=False) != 0:
        raise SystemExit("working tree not clean; commit or clean changes first")
    if sh(["git", "apply", "--check", str(patch_path)], check=False) != 0:
        print("patch does not apply; rejected")
        return None
    build_targets(backend)
    fd, tmp_name = tempfile.mkstemp(prefix="bench-baseline-")
    os.close(fd)
    shutil.copy2(ROOT / "target/release/bench", tmp_name)
    os.chmod(tmp_name, 0o755)
    sh(["git", "apply", str(patch_path)])
    return Path(tmp_name)


def gate(model, backend, runs, patch):
    patch_path = Path(patch) if patch else None
    if patch_path and patch_path.exists():
        baseline_bin = stage_baseline_and_apply(backend, patch_path)
        if baseline_bin is None:
            return False
        passed = False
        try:
            passed = run_gates(model, backend, runs, baseline_bin)
        finally:
            if not passed:
                sh(["git", "checkout", "--", "."], check=False)
            baseline_bin.unlink(missing_ok=True)
        return passed
    # Fallback when benchmarking an already-patched tree with no --patch file provided:
    # build baseline from HEAD into a temporary worktree or bail clearly.
    raise SystemExit("gate requires an existing --patch file on a clean tree to compare baseline vs patched")


def run(model, backend, runs):
    if sh(["git", "diff", "--quiet"], check=False) != 0:
        raise SystemExit("working tree not clean; commit first")
    target = KERNEL_CANDIDATES[backend][0]
    patch = "/tmp/self-improve.patch"
    profile(model, backend)
    generate(model, patch, target)
    baseline_bin = stage_baseline_and_apply(backend, patch)
    if baseline_bin is None:
        return
    try:
        if run_gates(model, backend, runs, baseline_bin):
            sh(
                [
                    "git",
                    "commit",
                    "-am",
                    f"self-improve: {Path(patch).stat().st_size}-byte kernel patch accepted by gate",
                ]
            )
            print("ACCEPTED and committed")
        else:
            sh(["git", "checkout", "--", "."])
            print("REVERTED (gate failed)")
    except SystemExit as e:
        sh(["git", "checkout", "--", "."])
        print("REVERTED:", e)
    finally:
        baseline_bin.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profile", "generate", "gate", "run"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--runs", type=int, default=7)
    ap.add_argument("--patch", default="/tmp/self-improve.patch")
    ap.add_argument("--patch-out", default="/tmp/self-improve.patch")
    a = ap.parse_args()
    if a.cmd == "profile":
        profile(a.model, a.backend)
    elif a.cmd == "generate":
        generate(a.model, a.patch_out, KERNEL_CANDIDATES[a.backend][0])
    elif a.cmd == "gate":
        ok = gate(a.model, a.backend, a.runs, a.patch)
        raise SystemExit(0 if ok else 1)
    elif a.cmd == "run":
        run(a.model, a.backend, a.runs)
