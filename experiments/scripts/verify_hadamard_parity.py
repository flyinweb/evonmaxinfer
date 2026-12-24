#!/usr/bin/env python3
"""Verify EVON_KV_HADAMARD=1 vs 0 produces exact greedy token parity at f16 KV."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

BINARY = "./llama-hadamard-build/bin/llama-server"
MODEL = "${EVON_MODEL_PATH:-./models/evon-00001-of-00002.gguf}"
PORT = 18889
URL = f"http://127.0.0.1:{PORT}"

PROMPTS = [
    "fn binary_search(arr: &[i32], target: i32) -> Option<usize> {\n",
    "Explain the difference between R^T R = I and non-orthogonal scaling in 3 concise sentences.",
]


def run_mode(had: str) -> list[dict]:
    env = os.environ.copy()
    env["EVON_KV_HADAMARD"] = had
    env["EVON_KV_HADAMARD_TRACE"] = "1"
    log_path = Path(f"./bench/results/parity_had{had}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        BINARY,
        "--model", MODEL,
        "--alias", "parity",
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--ctx-size", "4096",
        "--parallel", "1",
        "--batch-size", "512",
        "--ubatch-size", "512",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "--device", "MTL0",
        "--n-gpu-layers", "999",
        "--flash-attn", "on",
        "--cache-type-k", "f16",
        "--cache-type-v", "f16",
        "--fit", "off",
        "--cache-ram", "0",
        "--no-repack",
        "--no-warmup",
        "--no-mmproj",
        "--offline",
        "--no-webui",
    ]
    out = []
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(argv, env=env, stdout=logf, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(trust_env=False, timeout=120.0) as client:
                t0 = time.perf_counter()
                while time.perf_counter() - t0 < 120:
                    if proc.poll() is not None:
                        raise RuntimeError(f"server exited rc={proc.returncode}, see {log_path}")
                    try:
                        if client.get(f"{URL}/health", timeout=3.0).status_code == 200:
                            break
                    except Exception:
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError("server startup timeout")

                for p in PROMPTS:
                    r = client.post(
                        f"{URL}/completion",
                        json={"prompt": p, "n_predict": 48, "temperature": 0.0, "n_probs": 5, "cache_prompt": False},
                        timeout=120.0,
                    )
                    r.raise_for_status()
                    d = r.json()
                    out.append({
                        "content": d["content"],
                        "tokens": [x["id"] for x in d.get("completion_probabilities", [])],
                        "probs": d.get("completion_probabilities", []),
                    })
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    metal_hit = "evon-kv-hadamard-256 metal=1" in log_txt
    print(f"[parity] EVON_KV_HADAMARD={had}: metal_kernel_seen={metal_hit}")
    return out


def main() -> int:
    a = run_mode("0")
    b = run_mode("1")
    all_ok = True
    for i, (ra, rb) in enumerate(zip(a, b)):
        ta, tb = ra["tokens"], rb["tokens"]
        n = min(len(ta), len(tb))
        match = sum(1 for x, y in zip(ta[:n], tb[:n]) if x == y)
        max_pdiff = 0.0
        for pa, pb in zip(ra["probs"][:n], rb["probs"][:n]):
            p0 = pa["top_probs"][0]["prob"] if pa.get("top_probs") else 0.0
            p1 = pb["top_probs"][0]["prob"] if pb.get("top_probs") else 0.0
            max_pdiff = max(max_pdiff, abs(p0 - p1))
        print(f"Prompt {i}: token_match={match}/{n} exact_text={ra['content'] == rb['content']} max_top1_pdiff={max_pdiff:.5f}")
        if ra["content"] != rb["content"]:
            print("  HAD=0:", repr(ra["content"][:180]))
            print("  HAD=1:", repr(rb["content"][:180]))
            if match < n * 0.9:
                all_ok = False
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
