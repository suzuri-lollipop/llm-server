#!/usr/bin/env python3
"""Basalt vs llm-server Decode/Prefill benchmark recorder and comparison table updater.

Zero third-party dependencies (Python 3 standard library only). Enforces each
model's officially recommended sampling parameters (`temperature`, `top_p`,
`min_p`, `top_k`, `min_k`) by default, stores normalized measurements in
`bench-results/basalt_compare.json`, and deterministically updates the
`<!-- BASALT_COMPARE_AUTOGEN:START -->` .. `<!-- BASALT_COMPARE_AUTOGEN:END -->`
table in `docs/basalt-comparison.md`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECORDS = ROOT / "bench-results" / "basalt_compare.json"
DEFAULT_DOC = ROOT / "docs" / "basalt-comparison.md"
START_MARKER = "<!-- BASALT_COMPARE_AUTOGEN:START -->"
END_MARKER = "<!-- BASALT_COMPARE_AUTOGEN:END -->"

# Official recommended sampling parameters per model family.
# Keep in sync with `ModelConfig::recommended_sampling()` in
# `crates/engine-core/src/config.rs` and `docs/basalt-comparison.md` §0.1.
OFFICIAL_SAMPLING_PROFILES: dict[str, dict[str, Any]] = {
    "qwen4": {
        "label": "qwen4-official-thinking",
        "temperature": 1.0,
        "top_p": 0.95,
        "min_p": 0.0,
        "top_k": 20,
        "min_k": 1,
    },
    "qwen4-nonthinking": {
        "label": "qwen4-official-nonthinking",
        "temperature": 0.7,
        "top_p": 0.80,
        "min_p": 0.0,
        "top_k": 20,
        "min_k": 1,
    },
    "hy4": {
        "label": "hy4-flash-official",
        "temperature": 0.9,
        "top_p": 1.0,
        "min_p": 0.0,
        "top_k": 0,
        "min_k": 1,
    },
    "deepseek41": {
        "label": "deepseek41-official",
        "temperature": 1.0,
        "top_p": 0.95,
        "min_p": 0.0,
        "top_k": 0,
        "min_k": 1,
    },
    "qwen3": {
        "label": "qwen3-official-thinking",
        "temperature": 0.6,
        "top_p": 0.95,
        "min_p": 0.0,
        "top_k": 20,
        "min_k": 1,
    },
    "qwen2": {
        "label": "qwen2.5-official",
        "temperature": 0.7,
        "top_p": 0.80,
        "min_p": 0.0,
        "top_k": 20,
        "min_k": 1,
    },
    "llama": {
        "label": "llama-official",
        "temperature": 0.6,
        "top_p": 0.90,
        "min_p": 0.0,
        "top_k": 0,
        "min_k": 1,
    },
}

PROFILE_ALIASES: dict[str, str] = {
    "qwen4-thinking": "qwen4",
    "qwen4exp": "qwen4",
    "hy4-flash": "hy4",
    "hy4flash": "hy4",
    "hy_v4_flash": "hy4",
    "deepseek-v4.1": "deepseek41",
    "deepseek-v4.1-flash": "deepseek41",
    "qwen3moe": "qwen3",
    "qwen2moe": "qwen2",
}

# Must stay aligned with `PromptPreset::text()` in `crates/bench/src/main.rs`.
PROMPT_PRESETS: dict[str, str] = {
    "conversation": (
        "User: Our inference server has a spike in tail inter-token latency whenever a "
        "4096-token prefill arrives concurrently with 4 active decode streams. What metrics "
        "and scheduler knobs should we inspect first?\n"
        "Assistant: Check three areas in order: (1) verify that decode steps run strictly "
        "before prefill chunks in each scheduler pass, (2) measure whether mixed-step "
        "prefill piggybacking is capped via --decode-prefill-tokens and "
        "--decode-prefill-interval so heavy chunks wait between decode ticks, and (3) "
        "inspect whether host-to-device DMA on the compute stream stalls the next layer's "
        "attention kernel. Once those bounds are isolated, compare P95 ITL before and "
        "after lowering the decode-time prefill token allowance.\n"
        "User: The mixed-step cap eliminated the P99 spike, but now long-context "
        "single-stream prefill TTFT is still compute-bound on non-MLA attention layers.\n"
        "Assistant: Switching standard paged attention prefill from per-token scalar dot "
        "products to GQA-shared tiled Tensor Core FlashAttention reduces redundant global "
        "memory reads by the GQA ratio while saturating matrix units.\n"
    ),
    "prose": (
        "Modern autoregressive language model serving balances two fundamentally different "
        "hardware regimes within the same continuous batching loop. During the prefill "
        "phase, processing hundreds or thousands of input tokens in parallel pushes "
        "attention projections, gated linear recurrences, and routed mixture-of-experts "
        "blocks toward compute intensity where tensor cores and wide memory tiles dominate "
        "execution time. Conversely, the decode phase advances only one token or a compact "
        "speculative verification window per sequence, transforming every step into a "
        "memory-bandwidth-bound sweep across model weights and paged key-value blocks. "
        "Bridging both regimes on workstation PCIe topologies requires careful budget "
        "separation, asynchronous copy staging, and bit-exact numerical equivalence "
        "against floating-point reference implementations across quantization formats.\n"
    ),
    "structured": (
        '{"schema_version":"2.1","service":"llm-server","scheduler":{"block_size":16,'
        '"max_num_batched_tokens":4096,"decode_prefill_tokens":64,'
        '"decode_prefill_interval":2},"models":[{"id":"hy4-flash","quant":"NVFP4",'
        '"kv_cache":"int8","context_len":262144,"speculative":{"drafter":"dfly2",'
        '"max_k":4,"lossless_stochastic":true}},{"id":"qwen4-35b-a3b","quant":"Q8_0",'
        '"kv_cache":"f16","recurrent_layers":30,"full_attention_interval":4}]}\n'
        "SELECT request_id, p95_itl_ms, prefill_tok_s, accept_rate FROM bench_runs "
        "WHERE backend = 'cuda' AND max_dlogit < 1e-2 ORDER BY recorded_at DESC LIMIT 20;\n"
    ),
}


def now_date() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")


def detect_git_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def detect_hardware(backend: str) -> str:
    if backend == "cpu":
        return f"CPU ({os.cpu_count() or 1} logical cores)"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        names = [line.strip() for line in out.splitlines() if line.strip()]
        if names:
            counts: dict[str, int] = {}
            for name in names:
                counts[name] = counts.get(name, 0) + 1
            parts = [f"{n} x{c}" if c > 1 else n for n, c in counts.items()]
            return " + ".join(parts)
    except Exception:
        pass
    return backend.upper()


def infer_sampling_profile(hint: str) -> str | None:
    s = hint.lower()
    if "qwen4" in s or "qwen3.8" in s:
        return "qwen4"
    if "hy4" in s or "hy_v4" in s or "hunyuan" in s:
        return "hy4"
    if "deepseek" in s or "dsv41" in s:
        return "deepseek41"
    if "qwen3" in s:
        return "qwen3"
    if "qwen2" in s:
        return "qwen2"
    if any(k in s for k in ("llama", "stories", "mistral", "mixtral", "synthetic")):
        return "llama"
    return None


def resolve_sampling_config(
    *,
    profile_arg: str | None,
    model_hint: str,
    temperature: float | None,
    top_p: float | None,
    min_p: float | None,
    top_k: int | None,
    min_k: int | None,
    reasoning_effort: str | None = None,
    allow_non_official: bool,
) -> dict[str, Any]:
    if profile_arg:
        key = PROFILE_ALIASES.get(profile_arg.lower(), profile_arg.lower())
        if key not in OFFICIAL_SAMPLING_PROFILES:
            valid = ", ".join(sorted(OFFICIAL_SAMPLING_PROFILES.keys()))
            raise SystemExit(
                f"unknown --sampling-profile '{profile_arg}'; expected one of: {valid}"
            )
    else:
        key = infer_sampling_profile(model_hint)
        if key is None:
            valid = ", ".join(sorted(OFFICIAL_SAMPLING_PROFILES.keys()))
            raise SystemExit(
                f"cannot infer official sampling profile from '{model_hint}'; "
                f"pass --sampling-profile <{valid}> so benchmarks always use official parameters"
            )

    base = dict(OFFICIAL_SAMPLING_PROFILES[key])
    overrides = {
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "top_k": top_k,
        "min_k": min_k,
    }
    has_override = any(v is not None for v in overrides.values())
    if has_override and not allow_non_official:
        raise SystemExit(
            f"overriding official sampling parameters ({base['label']}: "
            f"temp={base['temperature']}, top_p={base['top_p']}, min_p={base['min_p']}, "
            f"top_k={base['top_k']}, min_k={base['min_k']}) is blocked by default; "
            f"omit overrides or pass --allow-non-official explicitly"
        )
    for k, v in overrides.items():
        if v is not None:
            base[k] = v
    if has_override:
        base["label"] = f"{base['label']}+custom"
    if reasoning_effort:
        base["reasoning_effort"] = reasoning_effort
    return base


def format_sampling_summary(sp: dict[str, Any]) -> str:
    s = (
        f"temp={sp['temperature']} top_p={sp['top_p']} min_p={sp['min_p']} "
        f"top_k={sp['top_k']} min_k={sp['min_k']}"
    )
    if sp.get("reasoning_effort"):
        s += f" effort={sp['reasoning_effort']}"
    return s


def parse_presets(raw: str) -> list[str]:
    items = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not items:
        raise SystemExit("empty --presets list")
    for p in items:
        if p != "none" and p not in PROMPT_PRESETS:
            valid = ", ".join([*PROMPT_PRESETS.keys(), "none"])
            raise SystemExit(f"unknown preset '{p}'; expected one of: {valid}")
    return items


def load_store(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"records": {}}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("records"), dict):
        raise SystemExit(f"invalid record store format in {path}")
    return data


def save_store(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    tmp.replace(path)


def record_key(engine: str, model_key: str, workload: str) -> str:
    return f"{engine}::{model_key}::{workload}"


def upsert_record(data: dict[str, Any], rec: dict[str, Any]) -> None:
    key = record_key(rec["engine"], rec["model_key"], rec["workload"])
    data["records"][key] = rec


def parse_bench_json(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            return json.loads(s)
    raise RuntimeError(f"bench output contained no JSON line:\n{stdout}")


def parse_sse_events(
    timed_lines: list[tuple[float, str]],
    t0: float,
    fallback_prompt_tokens: int,
) -> dict[str, Any]:
    """Compute TTFT, prefill tok/s, and decode tok/s from timestamped SSE lines.

    `decode_tok_s` excludes TTFT by measuring only `(completion_tokens - 1)` across
    `(t_last - t_first)`, where `t_first` and `t_last` track the first and last
    non-empty text/reasoning deltas.
    """
    t_first: float | None = None
    t_last: float | None = None
    emitted_chunks = 0
    prompt_tokens = fallback_prompt_tokens
    completion_tokens = 0

    for ts, raw_line in timed_lines:
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(obj.get("usage"), dict):
            u = obj["usage"]
            if isinstance(u.get("prompt_tokens"), int) and u["prompt_tokens"] > 0:
                prompt_tokens = u["prompt_tokens"]
            if isinstance(u.get("completion_tokens"), int) and u["completion_tokens"] > 0:
                completion_tokens = u["completion_tokens"]
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        ch0 = choices[0] if isinstance(choices[0], dict) else {}
        text = ""
        if isinstance(ch0.get("delta"), dict):
            d = ch0["delta"]
            text = (d.get("content") or "") + (d.get("reasoning_content") or "")
        elif isinstance(ch0.get("text"), str):
            text = ch0["text"]
        if text:
            emitted_chunks += 1
            if t_first is None:
                t_first = ts
            t_last = ts

    if completion_tokens == 0:
        completion_tokens = emitted_chunks
    if t_first is None:
        raise RuntimeError("SSE stream produced no non-empty content or reasoning delta")

    ttft_s = max(t_first - t0, 1e-6)
    ttft_ms = ttft_s * 1000.0
    prefill_tok_s = (prompt_tokens / ttft_s) if prompt_tokens > 0 else 0.0
    if completion_tokens > 1 and t_last is not None and t_last > t_first:
        decode_tok_s = (completion_tokens - 1) / (t_last - t_first)
    else:
        decode_tok_s = 0.0
    return {
        "prompt_tokens": prompt_tokens,
        "decode_tokens": completion_tokens,
        "ttft_ms": ttft_ms,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
    }


def wait_http_ready(url: str, timeout_s: float, proc: subprocess.Popen[bytes] | None) -> None:
    deadline = time.monotonic() + timeout_s
    base = url.rstrip("/")
    probes = (f"{base}/health", f"{base}/v1/models")
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"launched server exited early with code {proc.returncode}")
        for probe in probes:
            try:
                req = urllib.request.Request(probe, method="GET")
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    if 200 <= resp.status < 300:
                        if probe.endswith("/health"):
                            body = resp.read().decode("utf-8", errors="replace").strip()
                            if body:
                                try:
                                    obj = json.loads(body)
                                    if isinstance(obj, dict) and obj.get("loaded") is False:
                                        break
                                except json.JSONDecodeError:
                                    pass
                        return
            except urllib.error.HTTPError as exc:
                if probe.endswith("/health") and exc.code != 404:
                    break
            except Exception:
                pass
        time.sleep(0.5)
    raise RuntimeError(f"server at {base} did not become ready within {timeout_s:.0f}s")


def run_sse_request(
    url: str,
    endpoint: str,
    api_model: str,
    prompt_text: str,
    max_tokens: int,
    sampling: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    full_url = f"{url.rstrip('/')}/{endpoint.lstrip('/')}"
    common: dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
        "min_p": sampling["min_p"],
        "top_k": sampling["top_k"],
        "min_k": sampling["min_k"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if endpoint.rstrip("/").endswith("/chat/completions"):
        if sampling.get("reasoning_effort"):
            common["reasoning_effort"] = sampling["reasoning_effort"]
        body = {"messages": [{"role": "user", "content": prompt_text}], **common}
    else:
        body = {"prompt": prompt_text, **common}
    if api_model:
        body["model"] = api_model

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        full_url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    timed_lines: list[tuple[float, str]] = []
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            timed_lines.append((time.perf_counter(), raw.decode("utf-8", errors="replace")))
    approx_prompt = max(1, len(prompt_text) // 4)
    return parse_sse_events(timed_lines, t0, approx_prompt)


def format_rate(v: float | None) -> str:
    if v is None or v <= 0.0:
        return "未計測"
    if v >= 1000.0:
        return f"{v:.0f}"
    if v >= 100.0:
        return f"{v:.1f}"
    return f"{v:.2f}"


def format_ratio(ours: float | None, basalt: float | None) -> str:
    if ours is None or basalt is None or ours <= 0.0 or basalt <= 0.0:
        return "—"
    return f"**{ours / basalt:.2f}x**"


def render_autogen_table(records: dict[str, Any]) -> str:
    if not records:
        return (
            "_自動計測レコードは未登録です。実機計測後に "
            "`python3 tools/bench/basalt_compare.py record-bench ... --update-doc` "
            "または `ab-http ... --update-doc` を実行すると、この表が自動生成されます。_"
        )

    pairs: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for rec in records.values():
        key = (rec["model_key"], rec["workload"])
        pairs.setdefault(key, {})[rec["engine"]] = rec

    lines = [
        "| モデル | ワークロード | 条件 / 量子化 / サンプリング | Basalt Decode (tok/s) | llm-server Decode (tok/s) | Decode 比 (ours/Basalt) | Basalt Prefill (tok/s) | llm-server Prefill (tok/s) | Prefill 比 (ours/Basalt) | 計測日 |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for (model_key, workload) in sorted(pairs.keys()):
        pair = pairs[(model_key, workload)]
        b = pair.get("basalt")
        o = pair.get("ours")
        ref = o or b
        assert ref is not None
        label = ref.get("model_label") or model_key
        notes_parts = []
        if b and b.get("notes"):
            notes_parts.append(f"Basalt: {b['notes']}")
        if o and o.get("notes"):
            notes_parts.append(f"ours: {o['notes']}")
        sp = ref.get("sampling")
        if isinstance(sp, dict) and "temperature" in sp:
            notes_parts.append(
                f"{sp.get('label', 'official')} ({format_sampling_summary(sp)})"
            )
        hw = ref.get("hardware") or ""
        cond = " / ".join(notes_parts)
        if hw and cond:
            cond = f"{hw}; {cond}"
        elif hw:
            cond = hw
        cond = (cond or "—").replace("|", "\\|")

        b_dec = b.get("decode_tok_s") if b else None
        o_dec = o.get("decode_tok_s") if o else None
        b_pre = b.get("prefill_tok_s") if b else None
        o_pre = o.get("prefill_tok_s") if o else None
        dates = [r.get("updated_at", "") for r in (b, o) if r and r.get("updated_at")]
        updated = max(dates) if dates else now_date()

        b_dec_s = format_rate(b_dec)
        o_dec_s = format_rate(o_dec)
        b_pre_s = format_rate(b_pre)
        o_pre_s = format_rate(o_pre)
        if o and o.get("ttft_ms"):
            o_pre_s = f"{o_pre_s} *(TTFT {o['ttft_ms']:.1f} ms)*"
        if b and b.get("ttft_ms"):
            b_pre_s = f"{b_pre_s} *(TTFT {b['ttft_ms']:.1f} ms)*"

        lines.append(
            f"| {label} | `{workload}` | {cond} | {b_dec_s} | {o_dec_s} | "
            f"{format_ratio(o_dec, b_dec)} | {b_pre_s} | {o_pre_s} | "
            f"{format_ratio(o_pre, b_pre)} | {updated} |"
        )
    return "\n".join(lines)


def update_markdown_doc(doc_path: Path, table_md: str, dry_run: bool) -> None:
    content = doc_path.read_text(encoding="utf-8")
    start_idx = content.find(START_MARKER)
    end_idx = content.find(END_MARKER)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise SystemExit(
            f"markers {START_MARKER} .. {END_MARKER} not found in {doc_path}"
        )
    replacement = f"{START_MARKER}\n{table_md}\n{END_MARKER}"
    updated = content[:start_idx] + replacement + content[end_idx + len(END_MARKER) :]
    if dry_run:
        print(table_md)
        return
    tmp = doc_path.with_suffix(".md.tmp")
    tmp.write_text(updated, encoding="utf-8")
    tmp.replace(doc_path)


def cmd_record_bench(args: argparse.Namespace) -> int:
    bench_bin = Path(args.bench_bin)
    if not bench_bin.is_absolute():
        bench_bin = ROOT / bench_bin
    if not bench_bin.exists():
        raise SystemExit(
            f"bench binary not found at {bench_bin}; build it with `cargo build --release -p bench --features cuda`"
        )
    presets = parse_presets(args.presets)
    model_path = Path(args.model)
    model_key = args.model_key or model_path.stem
    model_label = args.model_label or model_key
    sampling = resolve_sampling_config(
        profile_arg=args.sampling_profile,
        model_hint=f"{model_key} {args.model}",
        temperature=args.temperature,
        top_p=args.top_p,
        min_p=args.min_p,
        top_k=args.top_k,
        min_k=args.min_k,
        reasoning_effort=args.reasoning_effort,
        allow_non_official=args.allow_non_official,
    )
    hardware = args.hardware or detect_hardware(args.backend)
    store = load_store(Path(args.records))
    git_rev = detect_git_rev()
    updated_at = now_date()

    env = os.environ.copy()
    if args.backend == "cuda" and Path("/usr/local/cuda/bin").exists():
        env["PATH"] = f"/usr/local/cuda/bin:{env.get('PATH', '')}"

    for preset in presets:
        workload = (
            f"synthetic-{args.prompt_tokens}p-{args.decode_tokens}d"
            if preset == "none"
            else f"{preset}-{args.prompt_tokens}p-{args.decode_tokens}d"
        )
        ttfts: list[float] = []
        prefills: list[float] = []
        decodes: list[float] = []
        for run_idx in range(args.runs):
            cmd = [
                str(bench_bin),
                "run",
                "--model",
                args.model,
                "--backend",
                args.backend,
                "--kv",
                args.kv,
                "--prompt-tokens",
                str(args.prompt_tokens),
                "--decode-tokens",
                str(args.decode_tokens),
                "--spec",
                str(args.spec),
                "--seed",
                str(args.seed),
                "--temperature",
                str(sampling["temperature"]),
                "--top-p",
                str(sampling["top_p"]),
                "--min-p",
                str(sampling["min_p"]),
                "--top-k",
                str(sampling["top_k"]),
                "--min-k",
                str(sampling["min_k"]),
                "--json",
            ]
            if preset != "none":
                cmd.extend(["--prompt-preset", preset])
            if args.context_len is not None:
                cmd.extend(["--context-len", str(args.context_len)])
            if args.threads is not None:
                cmd.extend(["--threads", str(args.threads)])
            if args.host_experts:
                cmd.append("--host-experts")
            if args.verify_spec:
                cmd.append("--verify-spec")
            proc = subprocess.run(
                cmd,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"bench run failed (preset={preset}, run={run_idx + 1}):\n{proc.stderr}\n{proc.stdout}"
                )
            sample = parse_bench_json(proc.stdout)
            ttfts.append(float(sample["ttft_ms"]))
            prefills.append(float(sample["prefill_tok_s"]))
            decodes.append(float(sample["decode_tok_s"]))

        note_bits = [f"--backend {args.backend}", f"--kv {args.kv}", f"--spec {args.spec}"]
        if args.context_len is not None:
            note_bits.append(f"--context-len {args.context_len}")
        if args.host_experts:
            note_bits.append("--host-experts")
        if args.notes:
            note_bits.append(args.notes)
        rec = {
            "engine": "ours",
            "model_key": model_key,
            "model_label": model_label,
            "workload": workload,
            "hardware": hardware,
            "notes": " ".join(note_bits),
            "sampling": sampling,
            "prompt_tokens": args.prompt_tokens,
            "decode_tokens": args.decode_tokens,
            "ttft_ms": statistics.median(ttfts),
            "prefill_tok_s": statistics.median(prefills),
            "decode_tok_s": statistics.median(decodes),
            "runs": args.runs,
            "git_rev": git_rev,
            "updated_at": updated_at,
        }
        upsert_record(store, rec)
        print(
            f"[ours] {model_key} {workload} ({sampling['label']}: {format_sampling_summary(sampling)}): "
            f"prefill {rec['prefill_tok_s']:.1f} tok/s (TTFT {rec['ttft_ms']:.1f} ms), "
            f"decode {rec['decode_tok_s']:.2f} tok/s"
        )

    save_store(Path(args.records), store)
    if args.update_doc:
        table_md = render_autogen_table(store["records"])
        update_markdown_doc(Path(args.doc), table_md, dry_run=False)
        print(f"Updated {args.doc}")
    return 0


def _non_repeating_filler(target_chars: int, seed: int) -> str:
    """Generate diverse, non-repeating deterministic technical text (~4 chars/tok).

    Avoids exact repeated n-grams across blocks so neither engine gains artificial
    SuffixDrafter / prompt-lookup speedups during long-prefill or decode tests.
    """
    rng = random.Random(seed)
    adjectives = [
        "adaptive", "asymmetric", "atomic", "bounded", "calibrated", "causal", "chained",
        "coalesced", "compact", "concurrent", "contiguous", "coupled", "cyclic", "deferred",
        "dense", "deterministic", "differential", "direct", "distributed", "divergent", "dynamic",
        "elastic", "aligned", "encoded", "ephemeral", "explicit", "factored", "federated",
        "filtered", "finite", "fused", "gated", "granular", "grouped", "guarded", "hashed",
        "hierarchical", "hybrid", "immutable", "implicit", "indexed", "inlined", "interleaved",
        "isolated", "iterative", "layered", "lazy", "linear", "local", "locked", "mapped",
        "masked", "merged", "modular", "monotone", "multimodal", "nested", "nominal", "nonblocking",
        "normalized", "numeric", "observed", "ordered", "orthogonal", "overlapped", "packed",
        "paged", "parallel", "partial", "partitioned", "periodic", "persistent", "pinned",
        "pipelined", "planar", "pooled", "portable", "predictive", "pruned", "quantized", "queued",
        "radial", "ranked", "recurrent", "reduced", "regional", "relaxed", "replicated", "resident",
        "rotated", "routed", "sampled", "scaled", "scheduled", "scoped", "segmented", "selective",
        "sequential", "sharded", "shared", "shifted", "signed", "sparse", "spatial", "speculative",
        "split", "staged", "static", "strided", "striped", "symmetric", "synchronous", "tabular",
        "tagged", "temporal", "threaded", "tiled", "tokenized", "tracked", "transient", "typed",
        "unaligned", "unbiased", "unified", "unsigned", "variable", "vectorized", "verified", "virtual",
    ]
    nouns = [
        "accumulator", "activation", "adapter", "allocator", "aperture", "arena", "barrier",
        "batch", "bias", "bitmap", "block", "boundary", "bracket", "branch", "bucket", "buffer",
        "bus", "cache", "calendar", "channel", "checkpoint", "chunk", "circuit", "clause", "clock",
        "cluster", "codebook", "column", "compressor", "context", "controller", "counter", "cursor",
        "decoder", "descriptor", "device", "digest", "dispatch", "domain", "doorbell", "drafter",
        "edge", "element", "embedding", "encoder", "engine", "entry", "epoch", "evaluator", "event",
        "expert", "exponent", "fabric", "facet", "fence", "field", "filter", "fingerprint", "fixture",
        "flag", "frame", "frontier", "gateway", "gradient", "graph", "grid", "guard", "handle",
        "hash", "header", "histogram", "horizon", "index", "indicator", "instance", "interval",
        "iterator", "journal", "kernel", "key", "lane", "latch", "lattice", "layout", "lease",
        "ledger", "limit", "link", "loader", "lookup", "mailbox", "manifest", "mantissa", "mapper",
        "margin", "marker", "matrix", "member", "message", "metric", "mirror", "module", "monitor",
        "node", "nonce", "norm", "offset", "operand", "oracle", "packet", "page", "pair", "panel",
        "parameter", "parser", "path", "payload", "phase", "pipeline", "plane", "pointer", "policy",
        "pool", "port", "prefix", "probe", "profile", "projection", "protocol", "queue", "radix",
        "range", "rank", "ratio", "reader", "record", "reducer", "region", "register", "relay",
        "replica", "request", "residue", "ring", "router", "row", "sample", "scale", "scanner",
        "schedule", "schema", "scope", "score", "sector", "segment", "selector", "sequence", "shard",
        "shift", "signal", "signature", "sink", "slab", "slice", "slot", "snapshot", "socket",
        "span", "stage", "state", "stencil", "stream", "stride", "struct", "subset", "summary",
        "symbol", "table", "tail", "target", "tensor", "thread", "threshold", "ticket", "tier",
        "tile", "timer", "token", "trace", "tracker", "transfer", "trellis", "tuple", "unit",
        "value", "vector", "verifier", "vertex", "view", "window", "worker", "workspace", "wrapper",
    ]
    verbs = [
        "absorbs", "advances", "aggregates", "aligns", "allocates", "annotates", "appends",
        "assigns", "balances", "binds", "bounds", "broadcasts", "caches", "calibrates", "captures",
        "chains", "checks", "clamps", "clears", "coalesces", "collects", "combines", "commits",
        "compacts", "compares", "compiles", "compresses", "computes", "confirms", "connects",
        "constrains", "converts", "copies", "counts", "decodes", "delegates", "delivers", "derives",
        "detects", "drains", "emits", "encodes", "enforces", "enqueues", "evaluates", "evicts",
        "expands", "exports", "extracts", "filters", "flushes", "folds", "forwards", "gathers",
        "groups", "guards", "handles", "hashes", "holds", "indexes", "ingests", "initializes",
        "inspects", "isolates", "joins", "keeps", "launches", "limits", "links", "loads", "locks",
        "logs", "maps", "masks", "measures", "merges", "migrates", "mirrors", "monitors", "moves",
        "normalizes", "notifies", "observes", "offsets", "orders", "packs", "pads", "pairs",
        "parses", "partitions", "persists", "pins", "pipelines", "plans", "polls", "pools",
        "populates", "prefetches", "prepares", "preserves", "probes", "projects", "promotes",
        "propagates", "prunes", "publishes", "quantizes", "queues", "ranks", "reads", "reclaims",
        "records", "recovers", "reduces", "refines", "registers", "replays", "reports", "reserves",
        "resolves", "restores", "retires", "rotates", "routes", "samples", "scales", "scans",
        "scatters", "schedules", "scores", "selects", "serializes", "serves", "shifts", "signals",
        "slices", "sorts", "splits", "stages", "stores", "streams", "stripes", "summarizes",
        "swaps", "syncs", "tags", "tracks", "transfers", "transforms", "trims", "updates",
        "validates", "verifies", "views", "waits", "warms", "wraps", "writes", "yields",
    ]
    out: list[str] = []
    total = 0
    idx = 1
    while total < target_chars:
        sent = (
            f"Note {idx:04d} ({rng.randint(1000, 999999)}): the {rng.choice(adjectives)} "
            f"{rng.choice(nouns)} {rng.choice(verbs)} each {rng.choice(adjectives)} "
            f"{rng.choice(nouns)} across {rng.randint(2, 64)} {rng.choice(nouns)}s "
            f"at {rng.uniform(0.12, 98.75):.2f} ms using {rng.choice(adjectives)} "
            f"{rng.choice(nouns)} {rng.randint(10, 4096)}. "
        )
        out.append(sent)
        total += len(sent)
        idx += 1
    return "".join(out)[:target_chars]


def build_prompt_text(
    preset: str,
    target_prompt_tokens: int | None = None,
    cold_prefill: bool = False,
    run_tag: str = "",
) -> str:
    base = PROMPT_PRESETS.get(preset, PROMPT_PRESETS["conversation"])
    if target_prompt_tokens and target_prompt_tokens > 0:
        # Approximate 4 chars/token; filler precedes the preset task instruction.
        target_chars = target_prompt_tokens * 4
        if target_chars > len(base) + 64:
            filler_chars = target_chars - len(base) - 64
            seed_val = (hash((preset, target_prompt_tokens)) & 0xFFFF_FFFF) ^ 0x51A7_1234
            filler = _non_repeating_filler(filler_chars, seed_val)
            base = (
                "Reference telemetry log (read thoroughly before answering):\n"
                + filler
                + "\n\nTask:\n"
                + base
            )
    if cold_prefill:
        nonce = run_tag or uuid.uuid4().hex
        base = f"[bench-nonce: {nonce}]\n{base}"
    return base


def _gpu_used_mib() -> list[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return [int(line.strip()) for line in out.splitlines() if line.strip()]
    except Exception:
        return []


def _mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return -1.0


def stop_server_process(
    proc: subprocess.Popen[bytes] | None,
    drain_timeout_s: float = 120.0,
    wait_min_ram_gib: float = 0.0,
    wait_max_vram_mib: int = 0,
) -> None:
    """Terminate a server's entire process group and wait for GPU/RAM release."""
    if proc is not None:
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            pgid = None
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        elif proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            if pgid is not None:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.wait(timeout=10)
    if wait_min_ram_gib > 0.0 or wait_max_vram_mib > 0:
        deadline = time.monotonic() + drain_timeout_s
        while time.monotonic() < deadline:
            basalt_alive = any(
                subprocess.run(
                    ["pgrep", "-x", name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                ).returncode
                == 0
                for name in ("basalt", "basalt-gguf")
            )
            ram_ok = wait_min_ram_gib <= 0.0 or _mem_available_gib() >= wait_min_ram_gib
            vram = _gpu_used_mib()
            vram_ok = (
                wait_max_vram_mib <= 0
                or not vram
                or all(u <= wait_max_vram_mib for u in vram)
            )
            if not basalt_alive and ram_ok and vram_ok:
                return
            time.sleep(1.0)
        print(
            f"[warn] drain wait reached {drain_timeout_s:.0f}s "
            f"(MemAvailable={_mem_available_gib():.1f} GiB, VRAM={_gpu_used_mib()} MiB)",
            file=sys.stderr,
        )


def run_http_suite(
    *,
    engine: str,
    url: str,
    endpoint: str,
    api_model: str,
    launch_cmd: str | None,
    ready_timeout: float,
    model_key: str,
    model_label: str,
    hardware: str,
    notes: str,
    sampling: dict[str, Any],
    presets: list[str],
    max_tokens: int,
    runs: int,
    request_timeout: float,
    store: dict[str, Any],
    cold_prefill: bool = False,
    target_prompt_tokens: int | None = None,
    drain_timeout: float = 120.0,
    wait_min_ram_gib: float = 0.0,
    wait_max_vram_mib: int = 0,
    log_file: str | None = None,
) -> None:
    proc: subprocess.Popen[bytes] | None = None
    log_fh = None
    git_rev = detect_git_rev()
    updated_at = now_date()
    try:
        if launch_cmd:
            argv = shlex.split(launch_cmd)
            if not argv:
                raise SystemExit("empty --launch-cmd")
            if log_file:
                Path(log_file).parent.mkdir(parents=True, exist_ok=True)
                log_fh = open(log_file, "wb")
            proc = subprocess.Popen(
                argv,
                cwd=ROOT,
                stdout=log_fh,
                stderr=subprocess.STDOUT if log_fh else None,
                start_new_session=True,
            )
            wait_http_ready(url, ready_timeout, proc)
        else:
            wait_http_ready(url, min(ready_timeout, 10.0), None)

        # Unmeasured warmup
        warmup_prompt = build_prompt_text(
            presets[0] if presets[0] != "none" else "conversation",
            target_prompt_tokens=None,
            cold_prefill=cold_prefill,
            run_tag=f"warmup-{uuid.uuid4().hex}",
        )
        _ = run_sse_request(
            url, endpoint, api_model, warmup_prompt, min(16, max_tokens), sampling, request_timeout
        )

        for preset in presets:
            ttfts: list[float] = []
            prefills: list[float] = []
            decodes: list[float] = []
            prompt_toks = 0
            decode_toks = 0
            for run_idx in range(runs):
                prompt_text = build_prompt_text(
                    preset,
                    target_prompt_tokens=target_prompt_tokens,
                    cold_prefill=cold_prefill,
                    run_tag=f"{preset}-r{run_idx}-{uuid.uuid4().hex[:12]}",
                )
                m = run_sse_request(
                    url, endpoint, api_model, prompt_text, max_tokens, sampling, request_timeout
                )
                ttfts.append(m["ttft_ms"])
                prefills.append(m["prefill_tok_s"])
                decodes.append(m["decode_tok_s"])
                prompt_toks = m["prompt_tokens"]
                decode_toks = m["decode_tokens"]
                print(
                    f"  [{engine}] {preset} run {run_idx + 1}/{runs}: "
                    f"p={m['prompt_tokens']} d={m['decode_tokens']} "
                    f"TTFT={m['ttft_ms']:.1f}ms prefill={m['prefill_tok_s']:.1f} tok/s "
                    f"decode={m['decode_tok_s']:.2f} tok/s"
                )
            p_label = f"{target_prompt_tokens}p" if target_prompt_tokens else f"{prompt_toks}p"
            cold_tag = "-cold" if cold_prefill else ""
            workload = f"{preset}-http{cold_tag}-{p_label}-{max_tokens}d"
            rec = {
                "engine": engine,
                "model_key": model_key,
                "model_label": model_label,
                "workload": workload,
                "hardware": hardware,
                "notes": notes,
                "sampling": sampling,
                "prompt_tokens": prompt_toks,
                "decode_tokens": decode_toks,
                "ttft_ms": statistics.median(ttfts),
                "prefill_tok_s": statistics.median(prefills),
                "decode_tok_s": statistics.median(decodes),
                "runs": runs,
                "cold_prefill": cold_prefill,
                "git_rev": git_rev,
                "updated_at": updated_at,
            }
            upsert_record(store, rec)
            print(
                f"[{engine}] {model_key} {workload} ({sampling['label']}: {format_sampling_summary(sampling)}): "
                f"prefill {rec['prefill_tok_s']:.1f} tok/s (TTFT {rec['ttft_ms']:.1f} ms), "
                f"decode {rec['decode_tok_s']:.2f} tok/s"
            )
    finally:
        stop_server_process(
            proc,
            drain_timeout_s=drain_timeout,
            wait_min_ram_gib=wait_min_ram_gib if launch_cmd else 0.0,
            wait_max_vram_mib=wait_max_vram_mib if launch_cmd else 0,
        )
        if log_fh is not None:
            log_fh.close()


def cmd_record_http(args: argparse.Namespace) -> int:
    presets = [p for p in parse_presets(args.presets) if p != "none"]
    if not presets:
        raise SystemExit("record-http requires at least one named preset")
    sampling = resolve_sampling_config(
        profile_arg=args.sampling_profile,
        model_hint=f"{args.model_key} {args.model_label or ''} {args.api_model}",
        temperature=args.temperature,
        top_p=args.top_p,
        min_p=args.min_p,
        top_k=args.top_k,
        min_k=args.min_k,
        reasoning_effort=args.reasoning_effort,
        allow_non_official=args.allow_non_official,
    )
    store = load_store(Path(args.records))
    hw = args.hardware or detect_hardware("cuda")
    run_http_suite(
        engine=args.engine,
        url=args.url,
        endpoint=args.endpoint,
        api_model=args.api_model,
        launch_cmd=args.launch_cmd,
        ready_timeout=args.ready_timeout,
        model_key=args.model_key,
        model_label=args.model_label or args.model_key,
        hardware=hw,
        notes=args.notes or "",
        sampling=sampling,
        presets=presets,
        max_tokens=args.max_tokens,
        runs=args.runs,
        request_timeout=args.request_timeout,
        store=store,
        cold_prefill=args.cold_prefill,
        target_prompt_tokens=args.target_prompt_tokens,
        drain_timeout=args.drain_timeout,
        wait_min_ram_gib=args.wait_min_ram_gib,
        wait_max_vram_mib=args.wait_max_vram_mib,
        log_file=args.log_file,
    )
    save_store(Path(args.records), store)
    if args.update_doc:
        table_md = render_autogen_table(store["records"])
        update_markdown_doc(Path(args.doc), table_md, dry_run=False)
        print(f"Updated {args.doc}")
    return 0


def cmd_ab_http(args: argparse.Namespace) -> int:
    presets = [p for p in parse_presets(args.presets) if p != "none"]
    if not presets:
        raise SystemExit("ab-http requires at least one named preset")
    sampling = resolve_sampling_config(
        profile_arg=args.sampling_profile,
        model_hint=f"{args.model_key} {args.model_label or ''} {args.api_model}",
        temperature=args.temperature,
        top_p=args.top_p,
        min_p=args.min_p,
        top_k=args.top_k,
        min_k=args.min_k,
        reasoning_effort=args.reasoning_effort,
        allow_non_official=args.allow_non_official,
    )
    store = load_store(Path(args.records))
    hw = args.hardware or detect_hardware("cuda")
    label = args.model_label or args.model_key
    basalt_url = args.basalt_url or f"http://127.0.0.1:{args.basalt_port}"
    ours_url = args.ours_url or f"http://127.0.0.1:{args.ours_port}"

    run_http_suite(
        engine="basalt",
        url=basalt_url,
        endpoint=args.endpoint,
        api_model=args.api_model,
        launch_cmd=args.basalt_launch,
        ready_timeout=args.ready_timeout,
        model_key=args.model_key,
        model_label=label,
        hardware=hw,
        notes=args.basalt_notes or "",
        sampling=sampling,
        presets=presets,
        max_tokens=args.max_tokens,
        runs=args.runs,
        request_timeout=args.request_timeout,
        store=store,
        cold_prefill=args.cold_prefill,
        target_prompt_tokens=args.target_prompt_tokens,
        drain_timeout=args.drain_timeout,
        wait_min_ram_gib=args.wait_min_ram_gib,
        wait_max_vram_mib=args.wait_max_vram_mib,
        log_file=args.basalt_log,
    )
    run_http_suite(
        engine="ours",
        url=ours_url,
        endpoint=args.endpoint,
        api_model=args.api_model,
        launch_cmd=args.ours_launch,
        ready_timeout=args.ready_timeout,
        model_key=args.model_key,
        model_label=label,
        hardware=hw,
        notes=args.ours_notes or "",
        sampling=sampling,
        presets=presets,
        max_tokens=args.max_tokens,
        runs=args.runs,
        request_timeout=args.request_timeout,
        store=store,
        cold_prefill=args.cold_prefill,
        target_prompt_tokens=args.target_prompt_tokens,
        drain_timeout=args.drain_timeout,
        wait_min_ram_gib=args.wait_min_ram_gib,
        wait_max_vram_mib=args.wait_max_vram_mib,
        log_file=args.ours_log,
    )
    save_store(Path(args.records), store)
    table_md = render_autogen_table(store["records"])
    print("\n" + table_md)
    if args.update_doc:
        update_markdown_doc(Path(args.doc), table_md, dry_run=False)
        print(f"\nUpdated {args.doc}")
    return 0


def cmd_update_doc(args: argparse.Namespace) -> int:
    store = load_store(Path(args.records))
    table_md = render_autogen_table(store["records"])
    update_markdown_doc(Path(args.doc), table_md, dry_run=args.dry_run)
    return 0


def cmd_selftest(_args: argparse.Namespace) -> int:
    # 1) Official sampling profile inference & override guard
    sp_q4 = resolve_sampling_config(
        profile_arg=None,
        model_hint="Qwen4-35B-A3B-NVFP4.basalt",
        temperature=None,
        top_p=None,
        min_p=None,
        top_k=None,
        min_k=None,
        allow_non_official=False,
    )
    assert sp_q4["temperature"] == 1.0 and sp_q4["top_p"] == 0.95 and sp_q4["top_k"] == 20
    assert sp_q4["min_p"] == 0.0 and sp_q4["min_k"] == 1

    sp_hy4 = resolve_sampling_config(
        profile_arg=None,
        model_hint="Hy4-flash-NVFP4.basalt",
        temperature=None,
        top_p=None,
        min_p=None,
        top_k=None,
        min_k=None,
        allow_non_official=False,
    )
    assert sp_hy4["temperature"] == 0.9 and sp_hy4["top_p"] == 1.0 and sp_hy4["top_k"] == 0

    sp_ds = resolve_sampling_config(
        profile_arg=None,
        model_hint="DeepSeek-V4.1-Flash-1214-STQ.basalt",
        temperature=None,
        top_p=None,
        min_p=None,
        top_k=None,
        min_k=None,
        allow_non_official=False,
    )
    assert sp_ds["temperature"] == 1.0 and sp_ds["top_p"] == 0.95 and sp_ds["top_k"] == 0

    # Override without --allow-non-official must fail-closed
    try:
        resolve_sampling_config(
            profile_arg="qwen4",
            model_hint="qwen4",
            temperature=0.0,
            top_p=None,
            min_p=None,
            top_k=None,
            min_k=None,
            allow_non_official=False,
        )
        raise AssertionError("expected override rejection without --allow-non-official")
    except SystemExit:
        pass

    # Unknown model without --sampling-profile must fail-closed
    try:
        resolve_sampling_config(
            profile_arg=None,
            model_hint="mystery-custom-model.gguf",
            temperature=None,
            top_p=None,
            min_p=None,
            top_k=None,
            min_k=None,
            allow_non_official=False,
        )
        raise AssertionError("expected fail-closed error for unknown model")
    except SystemExit:
        pass

    # 2) SSE TTFT, prefill tok/s, and decode tok/s separation test
    lines = [
        (10.50, 'data: {"choices":[{"delta":{"reasoning_content":"Think"}}]}\n'),
        (10.55, 'data: {"choices":[{"delta":{"content":" A"}}]}\n'),
        (10.60, 'data: {"choices":[{"delta":{"content":" B"}}]}\n'),
        (10.65, 'data: {"choices":[{"delta":{"content":" C"}}]}\n'),
        (
            10.70,
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":4}}\n',
        ),
        (10.71, "data: [DONE]\n"),
    ]
    parsed = parse_sse_events(lines, t0=10.0, fallback_prompt_tokens=50)
    assert abs(parsed["ttft_ms"] - 500.0) < 1e-6, parsed
    assert abs(parsed["prefill_tok_s"] - 200.0) < 1e-6, parsed
    assert abs(parsed["decode_tok_s"] - 20.0) < 1e-6, parsed

    # 3) Pairing, ratio calculation, sampling display, missing-side `未計測`, idempotent update
    store: dict[str, Any] = {"records": {}}
    upsert_record(
        store,
        {
            "engine": "basalt",
            "model_key": "qwen4-35b-nvfp4",
            "model_label": "Qwen4-35B-A3B (NVFP4)",
            "workload": "structured-512p-128d",
            "hardware": "RTX PRO 4000 Blackwell",
            "notes": "DFlash2",
            "sampling": sp_q4,
            "prompt_tokens": 512,
            "decode_tokens": 128,
            "ttft_ms": 50.0,
            "prefill_tok_s": 1000.0,
            "decode_tok_s": 200.0,
            "updated_at": "2026-12-19",
        },
    )
    upsert_record(
        store,
        {
            "engine": "ours",
            "model_key": "qwen4-35b-nvfp4",
            "model_label": "Qwen4-35B-A3B (NVFP4)",
            "workload": "structured-512p-128d",
            "hardware": "RTX PRO 4000 Blackwell",
            "notes": "blk.40 MTP",
            "sampling": sp_q4,
            "prompt_tokens": 512,
            "decode_tokens": 128,
            "ttft_ms": 25.0,
            "prefill_tok_s": 2000.0,
            "decode_tok_s": 250.0,
            "updated_at": "2026-12-19",
        },
    )
    upsert_record(
        store,
        {
            "engine": "ours",
            "model_key": "hy4-flash",
            "model_label": "Hy4-flash",
            "workload": "conversation-512p-128d",
            "hardware": "RTX PRO 4000 Blackwell x2",
            "notes": "--kv int8",
            "sampling": sp_hy4,
            "prompt_tokens": 512,
            "decode_tokens": 128,
            "ttft_ms": 100.0,
            "prefill_tok_s": 600.0,
            "decode_tok_s": 55.0,
            "updated_at": "2026-12-19",
        },
    )
    md = render_autogen_table(store["records"])
    assert "**1.25x**" in md, md
    assert "**2.00x**" in md, md
    assert "temp=1.0 top_p=0.95 min_p=0.0 top_k=20 min_k=1" in md, md
    assert "未計測" in md, md

    with tempfile.TemporaryDirectory() as td:
        doc = Path(td) / "cmp.md"
        doc.write_text(f"Header\n\n{START_MARKER}\nold\n{END_MARKER}\nFooter\n", encoding="utf-8")
        update_markdown_doc(doc, md, dry_run=False)
        once = doc.read_text(encoding="utf-8")
        update_markdown_doc(doc, md, dry_run=False)
        twice = doc.read_text(encoding="utf-8")
        assert once == twice, "doc update must be idempotent"
        assert "Header\n\n" in once and "\nFooter\n" in once

    # 4) Cold nonce and non-repeating prompt expansion check
    p1 = build_prompt_text("prose", target_prompt_tokens=512, cold_prefill=True, run_tag="n1")
    p2 = build_prompt_text("prose", target_prompt_tokens=512, cold_prefill=True, run_tag="n2")
    assert p1.startswith("[bench-nonce: n1]\n") and p2.startswith("[bench-nonce: n2]\n")
    assert p1 != p2 and len(p1) >= 2000

    # 5) reasoning_effort passthrough without requiring --allow-non-official
    sp_eff = resolve_sampling_config(
        profile_arg="hy4",
        model_hint="Hy4-flash-NVFP4.basalt",
        temperature=None,
        top_p=None,
        min_p=None,
        top_k=None,
        min_k=None,
        reasoning_effort="max",
        allow_non_official=False,
    )
    assert sp_eff["reasoning_effort"] == "max"
    assert "effort=max" in format_sampling_summary(sp_eff), sp_eff
    print("selftest: PASS")
    return 0


def add_sampling_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--sampling-profile",
        help="Official sampling profile (auto-inferred from model name when omitted; e.g. qwen4, qwen4-nonthinking, hy4, deepseek41, qwen3, llama)",
    )
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--min-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--min-k", type=int, default=None)
    p.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default=None,
        help="Optional chat-template reasoning_effort sent on /v1/chat/completions requests",
    )
    p.add_argument(
        "--allow-non-official",
        action="store_true",
        help="Explicitly allow overriding the model's official recommended sampling parameters",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Measure and tabulate Basalt vs llm-server Decode/Prefill performance per model using official recommended sampling parameters."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    rb = sub.add_parser("record-bench", help="Run ./target/release/bench run and record ours metrics")
    rb.add_argument("--bench-bin", default="target/release/bench")
    rb.add_argument("--model", required=True)
    rb.add_argument("--model-key")
    rb.add_argument("--model-label")
    rb.add_argument("--backend", default="cuda")
    rb.add_argument("--kv", default="auto")
    rb.add_argument("--context-len", type=int)
    rb.add_argument("--spec", type=int, default=0)
    rb.add_argument("--verify-spec", action="store_true")
    rb.add_argument("--host-experts", action="store_true")
    rb.add_argument("--threads", type=int)
    rb.add_argument("--prompt-tokens", type=int, default=512)
    rb.add_argument("--decode-tokens", type=int, default=128)
    rb.add_argument("--presets", default="conversation,prose,structured")
    rb.add_argument("--runs", type=int, default=3)
    rb.add_argument("--seed", type=int, default=42)
    add_sampling_args(rb)
    rb.add_argument("--hardware")
    rb.add_argument("--notes")
    rb.add_argument("--records", default=str(DEFAULT_RECORDS))
    rb.add_argument("--doc", default=str(DEFAULT_DOC))
    rb.add_argument("--update-doc", action="store_true")

    rh = sub.add_parser("record-http", help="Measure an OpenAI-compatible HTTP SSE server")
    rh.add_argument("--engine", required=True, choices=("basalt", "ours"))
    rh.add_argument("--url", default="http://127.0.0.1:8080")
    rh.add_argument("--endpoint", default="/v1/chat/completions")
    rh.add_argument("--api-model", default="")
    rh.add_argument("--launch-cmd")
    rh.add_argument("--ready-timeout", type=float, default=180.0)
    rh.add_argument("--request-timeout", type=float, default=180.0)
    rh.add_argument("--model-key", required=True)
    rh.add_argument("--model-label")
    rh.add_argument("--hardware")
    rh.add_argument("--notes")
    rh.add_argument("--presets", default="conversation,prose,structured")
    rh.add_argument("--max-tokens", type=int, default=128)
    rh.add_argument("--runs", type=int, default=3)
    rh.add_argument("--cold-prefill", action="store_true")
    rh.add_argument("--target-prompt-tokens", type=int, default=None)
    rh.add_argument("--drain-timeout", type=float, default=120.0)
    rh.add_argument("--wait-min-ram-gib", type=float, default=0.0)
    rh.add_argument("--wait-max-vram-mib", type=int, default=0)
    rh.add_argument("--log-file", default=None)
    add_sampling_args(rh)
    rh.add_argument("--records", default=str(DEFAULT_RECORDS))
    rh.add_argument("--doc", default=str(DEFAULT_DOC))
    rh.add_argument("--update-doc", action="store_true")

    ab = sub.add_parser("ab-http", help="Sequentially measure Basalt and llm-server via HTTP SSE")
    ab.add_argument("--model-key", required=True)
    ab.add_argument("--model-label")
    ab.add_argument("--endpoint", default="/v1/chat/completions")
    ab.add_argument("--api-model", default="")
    ab.add_argument("--basalt-url")
    ab.add_argument("--ours-url")
    ab.add_argument("--basalt-port", type=int, default=18081)
    ab.add_argument("--ours-port", type=int, default=18082)
    ab.add_argument("--basalt-launch")
    ab.add_argument("--ours-launch")
    ab.add_argument("--basalt-notes", default="")
    ab.add_argument("--ours-notes", default="")
    ab.add_argument("--basalt-log", default=None)
    ab.add_argument("--ours-log", default=None)
    ab.add_argument("--ready-timeout", type=float, default=180.0)
    ab.add_argument("--request-timeout", type=float, default=180.0)
    ab.add_argument("--hardware")
    ab.add_argument("--presets", default="conversation,prose,structured")
    ab.add_argument("--max-tokens", type=int, default=128)
    ab.add_argument("--runs", type=int, default=3)
    ab.add_argument("--cold-prefill", action="store_true")
    ab.add_argument("--target-prompt-tokens", type=int, default=None)
    ab.add_argument("--drain-timeout", type=float, default=120.0)
    ab.add_argument("--wait-min-ram-gib", type=float, default=0.0)
    ab.add_argument("--wait-max-vram-mib", type=int, default=0)
    add_sampling_args(ab)
    ab.add_argument("--records", default=str(DEFAULT_RECORDS))
    ab.add_argument("--doc", default=str(DEFAULT_DOC))
    ab.add_argument("--update-doc", action="store_true")

    ud = sub.add_parser("update-doc", help="Render recorded metrics into docs/basalt-comparison.md")
    ud.add_argument("--records", default=str(DEFAULT_RECORDS))
    ud.add_argument("--doc", default=str(DEFAULT_DOC))
    ud.add_argument("--dry-run", action="store_true")

    sub.add_parser("selftest", help="Run built-in unit checks")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "record-bench":
        return cmd_record_bench(args)
    if args.cmd == "record-http":
        return cmd_record_http(args)
    if args.cmd == "ab-http":
        return cmd_ab_http(args)
    if args.cmd == "update-doc":
        return cmd_update_doc(args)
    if args.cmd == "selftest":
        return cmd_selftest(args)
    parser.error(f"unknown command {args.cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
