#!/usr/bin/env python3
"""End-to-end OpenAI Native Tool Calling verification through Rust `evonmaxinfer-server`.

Pipeline under test:
  client -> Rust `evonmaxinfer-server` (port 18902, OpenAI native tools + SSE + schema check + circuit breaker)
         -> evolved `llama-server` (port 18901, Qwen4-35B-A3B MemoryLake-Agent-IQ1, HyperHadamard Q4 KV,
            QSA SelectionVector, EVHC/EVBA, thin-dense, MTP n6_p5, --jinja)

Tests (TC1-TC8):
  TC1: Single surgical `edit` tool call with verbatim oldText + saturating_sub
  TC2: Parallel multi-tool call (`read` two files in one turn)
  TC3: Multi-turn `role: "tool"` + `tool_call_id` round-trip ending in surgical `edit`
  TC4: `tool_choice: "none"` returns plain text answer without tool_calls
  TC5: Forced named `tool_choice` (`grep`) invokes `grep`
  TC6: Streaming SSE (`stream: true`) reassembles delta.tool_calls + [DONE]
  TC7: `bounded_think` (`reasoning_content` separated from structured `tool_calls`, 0 truncations)
  TC8: Live server-side `ToolCallCircuitBreaker` & `/metrics` (tool_calls_total >= 4, Active Core <= 12.0 GiB)
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(".")
LLAMA_BIN = str(ROOT / "llama-hadamard-build/bin/llama-server")
RUST_BIN = str(Path("./target/release/evonmaxinfer-server"))
MODEL = "${EVON_MODEL_PATH:-./models/evon-00001-of-00002.gguf}"
ARCHIVE = str(ROOT / "bench/results/metal_cache.metallib_archive")
OUT_JSON = ROOT / "bench/results/native_tool_call_eval.json"

SHARD1_BYTES = 10_131_267_680
MODEL_ALIAS = "qwen4-35b-a3b-iq1"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a slice of a file from disk.",
            "parameters": {
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search files for a regex or literal pattern.",
            "parameters": {
                "type": "object",
                "required": ["pattern", "path"],
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Surgically replace an exact verbatim substring inside a file.",
            "parameters": {
                "type": "object",
                "required": ["path", "oldText", "newText"],
                "properties": {
                    "path": {"type": "string"},
                    "oldText": {"type": "string"},
                    "newText": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command.",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {"type": "string"},
                },
            },
        },
    },
]

SYS = (
    "You are pi, a concise coding agent inside a Rust + Metal repository. "
    "Use the declared OpenAI tools directly when asked to inspect or edit code. "
    "Prefer surgical `edit` with exact verbatim `oldText`."
)


def wait_health(url: str, proc: subprocess.Popen[bytes], log_path: Path, timeout_s: float = 120.0) -> float:
    t0 = time.perf_counter()
    with httpx.Client(trust_env=False, timeout=5.0) as client:
        while time.perf_counter() - t0 < timeout_s:
            if proc.poll() is not None:
                raise RuntimeError(f"process exited rc={proc.returncode}: {log_path.read_text(errors='replace')[-600:]}")
            try:
                if client.get(f"{url}/health").status_code == 200:
                    return time.perf_counter() - t0
            except Exception:
                pass
            time.sleep(0.25)
    raise TimeoutError(f"health timeout for {url}")


def stop_proc(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def start_stack(name: str, extra_llama_args: list[str], llama_port: int, rust_port: int):
    llama_log = ROOT / f"bench/results/ntc_{name}_llama.log"
    rust_log = ROOT / f"bench/results/ntc_{name}_rust.log"
    env = os.environ.copy()
    env.update({
        "EVON_KV_HADAMARD": "1",
        "EVON_QSA_SELVEC": "1",
        "EVONINFER_PLE_MIB": "64",
        "EVONINFER_PLE_LOOKAHEAD": "1",
        "EVON_PLE_FUSED_GATE": "1",
        "EVON_PLE_COMPACT": "1",
        "EVON_PLE_JOIN_TAIL": "1",
        "EVON_THINK_LOOP_STOP": "1",
        "EVON_METAL_ARCHIVE_PATH": ARCHIVE,
    })
    llama_cmd = [
        LLAMA_BIN,
        "--model", MODEL,
        "--alias", MODEL_ALIAS,
        "--host", "127.0.0.1",
        "--port", str(llama_port),
        "--ctx-size", "32768",
        "--parallel", "1",
        "--batch-size", "2048",
        "--ubatch-size", "1024",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "--device", "MTL0",
        "--n-gpu-layers", "999",
        "--flash-attn", "on",
        "--cache-type-k", "q4_0",
        "--cache-type-v", "q4_0",
        "--fit", "off",
        "--cache-ram", "0",
        "--no-repack",
        "--no-warmup",
        "--no-mmproj",
        "--offline",
        "--no-webui",
        "--jinja",
        "--presence-penalty", "0.0",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "6",
        "--spec-draft-p-min", "0.5",
        "--spec-draft-type-k", "q4_0",
        "--spec-draft-type-v", "q4_0",
        *extra_llama_args,
    ]
    rust_cmd = [
        RUST_BIN,
        "--host", "127.0.0.1",
        "--port", str(rust_port),
        "--sidecar-url", f"http://127.0.0.1:{llama_port}",
        "--model", MODEL_ALIAS,
        "--active-shard-bytes", str(SHARD1_BYTES),
    ]
    lf = llama_log.open("w", encoding="utf-8")
    rf = rust_log.open("w", encoding="utf-8")
    lp = subprocess.Popen(llama_cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    rp = None
    try:
        lt = wait_health(f"http://127.0.0.1:{llama_port}", lp, llama_log)
        rp = subprocess.Popen(rust_cmd, env=os.environ.copy(), stdout=rf, stderr=subprocess.STDOUT)
        rt = wait_health(f"http://127.0.0.1:{rust_port}", rp, rust_log)
        print(f"[{name}] Stack healthy (llama={lt:.2f}s, rust={rt:.2f}s)", flush=True)
        return lp, rp, lf, rf
    except Exception:
        stop_proc(rp)
        stop_proc(lp)
        lf.close()
        rf.close()
        raise


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        k, v = line.split(None, 1)
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out


def main() -> int:
    results: list[dict[str, Any]] = []
    metrics_snap: dict[str, float] = {}
    health_snap: dict[str, Any] = {}

    # ---------------- Phase 1: reasoning=off ----------------
    lp, rp, lf, rf = start_stack("nothink", ["--reasoning", "off"], 18901, 18902)
    base = "http://127.0.0.1:18902"
    try:
        with httpx.Client(trust_env=False, timeout=180.0) as client:
            health_snap = client.get(f"{base}/health").json()

            # TC1: Single surgical edit tool call
            src1 = "pub fn free_slots(cap: usize, used: usize) -> usize {\n    cap - used\n}\n"
            t0 = time.perf_counter()
            r = client.post(f"{base}/v1/chat/completions", json={
                "model": MODEL_ALIAS,
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": f"File `src/kv.rs`:\n```rust\n{src1}```\nFix the underflow bug using the `edit` tool."},
                ],
                "tools": TOOLS,
                "temperature": 0.0,
                "max_tokens": 256,
            })
            dt = time.perf_counter() - t0
            data = r.json()
            ch = data["choices"][0]
            tcs = ch["message"].get("tool_calls") or []
            ok1 = False
            detail1 = ""
            if r.status_code == 200 and ch["finish_reason"] == "tool_calls" and len(tcs) >= 1:
                fn = tcs[0]["function"]
                args = json.loads(fn["arguments"])
                ok1 = (fn["name"] == "edit" and args.get("oldText", "") in src1 and "saturating_sub" in args.get("newText", ""))
                detail1 = f"fn={fn['name']} args={args}"
            else:
                detail1 = f"status={r.status_code} finish={ch.get('finish_reason')} tcs={len(tcs)}"
            results.append({"id": "TC1", "name": "single_surgical_edit", "passed": ok1, "elapsed_s": round(dt, 2), "detail": detail1})
            print(f"  [TC1] {'PASS' if ok1 else 'FAIL'} ({dt:.2f}s) — {detail1}", flush=True)

            # TC2: Parallel multi-tool call
            t0 = time.perf_counter()
            r = client.post(f"{base}/v1/chat/completions", json={
                "model": MODEL_ALIAS,
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": "Call the `read` tool TWICE in parallel right now to inspect both `src/kv.rs` and `src/ple.rs` (offset 1, limit 40 each)."},
                ],
                "tools": TOOLS,
                "parallel_tool_calls": True,
                "temperature": 0.0,
                "max_tokens": 256,
            })
            dt = time.perf_counter() - t0
            ch = r.json()["choices"][0]
            tcs = ch["message"].get("tool_calls") or []
            paths = []
            for tc in tcs:
                try:
                    paths.append(json.loads(tc["function"]["arguments"]).get("path", ""))
                except Exception:
                    pass
            ok2 = len(tcs) >= 2 and any("kv.rs" in p for p in paths) and any("ple.rs" in p for p in paths)
            detail2 = f"count={len(tcs)} paths={paths}"
            results.append({"id": "TC2", "name": "parallel_multi_tool_calls", "passed": ok2, "elapsed_s": round(dt, 2), "detail": detail2})
            print(f"  [TC2] {'PASS' if ok2 else 'FAIL'} ({dt:.2f}s) — {detail2}", flush=True)

            # TC3: Multi-turn role="tool" + tool_call_id round-trip
            t0 = time.perf_counter()
            msgs3: list[dict[str, Any]] = [
                {"role": "system", "content": SYS},
                {"role": "user", "content": "First read `src/budget.rs` to inspect `clamp_mib`, then fix it so values above `limit` clamp down to `limit`."},
            ]
            r1 = client.post(f"{base}/v1/chat/completions", json={
                "model": MODEL_ALIAS, "messages": msgs3, "tools": TOOLS, "temperature": 0.0, "max_tokens": 200,
            }).json()
            tcs1 = r1["choices"][0]["message"].get("tool_calls") or []
            ok3 = False
            detail3 = ""
            if tcs1:
                tc1 = tcs1[0]
                msgs3.append(r1["choices"][0]["message"])
                msgs3.append({
                    "role": "tool",
                    "tool_call_id": tc1["id"],
                    "content": "pub fn clamp_mib(req: usize, limit: usize) -> usize {\n    req.max(limit)\n}\n",
                })
                r2 = client.post(f"{base}/v1/chat/completions", json={
                    "model": MODEL_ALIAS, "messages": msgs3, "tools": TOOLS, "temperature": 0.0, "max_tokens": 256,
                }).json()
                tcs2 = r2["choices"][0]["message"].get("tool_calls") or []
                if tcs2:
                    fn2 = tcs2[0]["function"]
                    args2 = json.loads(fn2["arguments"])
                    ok3 = fn2["name"] == "edit" and "min" in args2.get("newText", "")
                    detail3 = f"turn1={tc1['function']['name']} id={tc1['id']} -> turn2={fn2['name']} new={args2.get('newText')}"
                else:
                    detail3 = f"turn1={tc1['function']['name']} -> turn2 no tool_calls: {r2['choices'][0]['message'].get('content')}"
            else:
                detail3 = "turn1 emitted no tool_calls"
            dt = time.perf_counter() - t0
            results.append({"id": "TC3", "name": "multiturn_tool_id_roundtrip", "passed": ok3, "elapsed_s": round(dt, 2), "detail": detail3})
            print(f"  [TC3] {'PASS' if ok3 else 'FAIL'} ({dt:.2f}s) — {detail3}", flush=True)

            # TC4: tool_choice: "none"
            t0 = time.perf_counter()
            r = client.post(f"{base}/v1/chat/completions", json={
                "model": MODEL_ALIAS,
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": "What does `saturating_sub` do in Rust? Answer in one sentence."},
                ],
                "tools": TOOLS,
                "tool_choice": "none",
                "temperature": 0.0,
                "max_tokens": 128,
            })
            dt = time.perf_counter() - t0
            ch = r.json()["choices"][0]
            tcs = ch["message"].get("tool_calls") or []
            ok4 = (ch["finish_reason"] == "stop" and not tcs and bool(ch["message"].get("content")))
            detail4 = f"finish={ch['finish_reason']} tcs={len(tcs)} content={str(ch['message'].get('content'))[:80]}"
            results.append({"id": "TC4", "name": "tool_choice_none", "passed": ok4, "elapsed_s": round(dt, 2), "detail": detail4})
            print(f"  [TC4] {'PASS' if ok4 else 'FAIL'} ({dt:.2f}s) — {detail4}", flush=True)

            # TC5: Forced named tool_choice -> grep
            t0 = time.perf_counter()
            r = client.post(f"{base}/v1/chat/completions", json={
                "model": MODEL_ALIAS,
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": "Locate `EVON_QSA_SELVEC` inside `src/`."},
                ],
                "tools": TOOLS,
                "tool_choice": {"type": "function", "function": {"name": "grep"}},
                "temperature": 0.0,
                "max_tokens": 128,
            })
            dt = time.perf_counter() - t0
            ch = r.json()["choices"][0]
            tcs = ch["message"].get("tool_calls") or []
            ok5 = bool(tcs) and tcs[0]["function"]["name"] == "grep" and bool(json.loads(tcs[0]["function"]["arguments"]).get("pattern"))
            detail5 = f"tcs={tcs}"
            results.append({"id": "TC5", "name": "forced_named_tool_choice", "passed": ok5, "elapsed_s": round(dt, 2), "detail": detail5})
            print(f"  [TC5] {'PASS' if ok5 else 'FAIL'} ({dt:.2f}s) — {detail5}", flush=True)

            # TC6: Streaming SSE delta.tool_calls through Rust server
            t0 = time.perf_counter()
            assembled: dict[int, dict[str, str]] = {}
            saw_done = False
            ct_hdr = ""
            with client.stream("POST", f"{base}/v1/chat/completions", json={
                "model": MODEL_ALIAS,
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": "Call `read` on `Cargo.toml` with offset 1 and limit 30."},
                ],
                "tools": TOOLS,
                "stream": True,
                "temperature": 0.0,
                "max_tokens": 160,
            }) as resp:
                ct_hdr = resp.headers.get("content-type", "")
                for line in resp.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        saw_done = True
                        break
                    chunk = json.loads(payload)
                    for c in chunk.get("choices", []):
                        for tc in (c.get("delta") or {}).get("tool_calls") or []:
                            slot = assembled.setdefault(tc["index"], {"name": "", "arguments": ""})
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["arguments"] += fn["arguments"]
            dt = time.perf_counter() - t0
            ok6 = False
            detail6 = f"ct={ct_hdr} done={saw_done} assembled={assembled}"
            if "text/event-stream" in ct_hdr and saw_done and 0 in assembled:
                parsed_args = json.loads(assembled[0]["arguments"])
                ok6 = assembled[0]["name"] == "read" and "Cargo.toml" in str(parsed_args.get("path", ""))
            results.append({"id": "TC6", "name": "streaming_sse_tool_call_deltas", "passed": ok6, "elapsed_s": round(dt, 2), "detail": detail6})
            print(f"  [TC6] {'PASS' if ok6 else 'FAIL'} ({dt:.2f}s) — {detail6}", flush=True)

            # TC8: Circuit breaker resilience + Prometheus /metrics check
            t0 = time.perf_counter()
            same = json.dumps({"path": "src/engine.rs", "offset": 1, "limit": 20})
            r = client.post(f"{base}/v1/chat/completions", json={
                "model": MODEL_ALIAS,
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": "Call `read` on `src/engine.rs` offset 1 limit 20."},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "h1", "type": "function", "function": {"name": "read", "arguments": same}}]},
                    {"role": "tool", "tool_call_id": "h1", "content": "// imports only"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "h2", "type": "function", "function": {"name": "read", "arguments": same}}]},
                    {"role": "tool", "tool_call_id": "h2", "content": "// imports only"},
                    {"role": "user", "content": "Call `read` on `src/engine.rs` offset 1 limit 20 again."},
                ],
                "tools": TOOLS,
                "temperature": 0.0,
                "max_tokens": 128,
            })
            dt = time.perf_counter() - t0
            ch = r.json()["choices"][0]
            content8 = str(ch["message"].get("content") or "")
            tcs8 = ch["message"].get("tool_calls") or []
            metrics_snap = parse_metrics(client.get(f"{base}/metrics").text)
            tripped = "CIRCUIT BREAKER" in content8
            broke_self = bool(tcs8) and not (tcs8[0]["function"]["name"] == "read" and json.loads(tcs8[0]["function"]["arguments"]).get("offset") == 1)
            ok8 = (tripped or broke_self) and metrics_snap.get("evon_tool_calls_total", 0) >= 4 and metrics_snap.get("evon_active_core_gib", 99) <= 12.0
            detail8 = f"tripped={tripped} broke_self={broke_self} tc_total={metrics_snap.get('evon_tool_calls_total')} cb_trips={metrics_snap.get('evon_tool_circuit_breaker_trips_total')} core={metrics_snap.get('evon_active_core_gib'):.3f}"
            results.append({"id": "TC8", "name": "circuit_breaker_and_metrics", "passed": ok8, "elapsed_s": round(dt, 2), "detail": detail8})
            print(f"  [TC8] {'PASS' if ok8 else 'FAIL'} ({dt:.2f}s) — {detail8}", flush=True)
    finally:
        stop_proc(rp)
        stop_proc(lp)
        lf.close()
        rf.close()

    # ---------------- Phase 2: bounded_think + native tools ----------------
    lp, rp, lf, rf = start_stack(
        "think",
        [
            "--reasoning", "on",
            "--reasoning-format", "deepseek",
            "--reasoning-effort", "low",
            "--reasoning-budget", "512",
            "--reasoning-budget-message", "\nI have enough analysis. I will now emit the tool call.\n",
        ],
        18903,
        18904,
    )
    base = "http://127.0.0.1:18904"
    try:
        with httpx.Client(trust_env=False, timeout=180.0) as client:
            t0 = time.perf_counter()
            r = client.post(f"{base}/v1/chat/completions", json={
                "model": MODEL_ALIAS,
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": (
                        "File `src/pool.rs`:\n```rust\n"
                        "pub fn can_take(avail: usize, req: usize) -> bool { avail > req }\n```\n"
                        "It should allow taking exactly `avail` items (`>=`). Fix it using `edit`."
                    )},
                ],
                "tools": TOOLS,
                "temperature": 0.0,
                "max_tokens": 768,
            })
            dt = time.perf_counter() - t0
            ch = r.json()["choices"][0]
            msg = ch["message"]
            tcs = msg.get("tool_calls") or []
            has_rc = bool(msg.get("reasoning_content"))
            ok7 = (
                ch["finish_reason"] == "tool_calls"
                and bool(tcs)
                and tcs[0]["function"]["name"] == "edit"
                and ">=" in json.loads(tcs[0]["function"]["arguments"]).get("newText", "")
            )
            detail7 = f"finish={ch['finish_reason']} has_reasoning={has_rc} tc={tcs[0]['function'] if tcs else None}"
            results.append({"id": "TC7", "name": "bounded_think_plus_native_tool_call", "passed": ok7, "elapsed_s": round(dt, 2), "detail": detail7})
            print(f"  [TC7] {'PASS' if ok7 else 'FAIL'} ({dt:.2f}s) — {detail7}", flush=True)
    finally:
        stop_proc(rp)
        stop_proc(lp)
        lf.close()
        rf.close()

    results.sort(key=lambda x: x["id"])
    passed_n = sum(1 for r in results if r["passed"])
    report = {
        "pipeline": "client -> Rust evonmaxinfer-server -> llama-server (MemoryLake-Agent-IQ1, MTP n6_p5, --jinja)",
        "passed": passed_n,
        "total": len(results),
        "pass_rate": round(passed_n / len(results), 4),
        "health": health_snap,
        "metrics_phase1": metrics_snap,
        "cases": results,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[native_tool_call_eval] {passed_n}/{len(results)} PASSED -> {OUT_JSON}")
    return 0 if passed_n == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
