#!/usr/bin/env python3
"""Wave 5c: Benchmark 64K NVMe materialized prefix snapshot (save + cold-restart restore).

Measures:
  - Cold 64K prefill time (s) and t/s
  - Snapshot save time (s) and NVMe file size (MiB)
  - Fresh-process cold start + NVMe restore time (s)
  - Follow-up pi tool-call generation equivalence (exact token parity vs cold-prefilled server)
  - Active Core, Peak RSS, Swap = 0 MB
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mem_watchdog import Watchdog
from pi_agent_bench import build_repo_context, load_tokenizer

ROOT = Path(".")
BINARY = str(ROOT / "llama-hadamard-build/bin/llama-server")
MODEL = "${EVON_MODEL_PATH:-./models/evon-00001-of-00002.gguf}"
TOKENIZER = Path("${EVON_TOKENIZER_PATH:-./models/tokenizer.json}")
SAVE_DIR = ROOT / "bench/results/slot_cache"
ARCHIVE = ROOT / "bench/results/metal_cache.metallib_archive"
PORT = 18896
URL = f"http://127.0.0.1:{PORT}"
SHARD1_GIB = 10_131_267_680 / (1024 ** 3)

ENV = {
    "EVON_KV_HADAMARD": "1",
    "EVONINFER_PLE_MIB": "64",
    "EVONINFER_PLE_LOOKAHEAD": "1",
    "EVON_PLE_FUSED_GATE": "1",
    "EVON_PLE_COMPACT": "1",
    "EVON_PLE_JOIN_TAIL": "1",
    "EVON_METAL_ARCHIVE_PATH": str(ARCHIVE),
}

def start_server(log_name: str, use_mtp: bool = False) -> tuple[subprocess.Popen, float]:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    log_p = ROOT / "bench/results" / log_name
    argv = [
        BINARY, "--model", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "--ctx-size", "82944", "--parallel", "1", "--load-mode", "mmap", "--lazy-mode", "on",
        "--device", "MTL0", "--n-gpu-layers", "999", "--flash-attn", "on",
        "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
        "--fit", "off", "--cache-ram", "0", "--no-repack", "--no-warmup", "--no-mmproj",
        "--offline", "--no-webui", "-b", "2048", "-ub", "1024",
        "--slot-save-path", str(SAVE_DIR),
    ]
    if use_mtp:
        argv += [
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "6",
            "--spec-draft-p-min", "0.5",
            "--spec-draft-type-k", "q4_0",
            "--spec-draft-type-v", "q4_0",
        ]
    env = os.environ.copy()
    env.update(ENV)
    f = log_p.open("w")
    t0 = time.perf_counter()
    proc = subprocess.Popen(argv, env=env, stdout=f, stderr=subprocess.STDOUT)
    with httpx.Client(trust_env=False, timeout=10.0) as client:
        while time.perf_counter() - t0 < 120:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited rc={proc.returncode}: {log_p.read_text()[-500:]}")
            try:
                if client.get(f"{URL}/health", timeout=2.0).status_code == 200:
                    return proc, round(time.perf_counter() - t0, 3)
            except Exception:
                pass
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("health timeout")

def stop_server(proc: subprocess.Popen):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

def main() -> int:
    tok = load_tokenizer(TOKENIZER)
    prefix, n_toks = build_repo_context(ROOT / "inferrax", tok, target_tokens=64512)
    suffix = "\n\n// pi task: write the fixed `available_for_experts` method from `src/pi_cache_guard.rs`:\n"
    full_prompt = prefix + suffix
    print(f"[snapshot] Built {n_toks:,}-token prefix", flush=True)

    snap_name = "pi_64k_q4_had.bin"
    snap_path = SAVE_DIR / snap_name
    if snap_path.exists():
        snap_path.unlink()

    # Phase 1: Cold 64K prefill + save snapshot
    proc, start1_s = start_server("snap_phase1.log", use_mtp=False)
    try:
        wd1 = Watchdog(proc.pid, limit_gib=12.0, interval=0.2)
        wd1.record("idle")
        with httpx.Client(trust_env=False, timeout=300.0) as client:
            t0 = time.perf_counter()
            r1 = client.post(f"{URL}/completion", json={
                "prompt": prefix, "n_predict": 1, "temperature": 0.0, "cache_prompt": True
            })
            r1.raise_for_status()
            cold_prefill_s = time.perf_counter() - t0
            d1 = r1.json()
            prompt_n = d1["timings"]["prompt_n"]
            cold_prefill_tps = d1["timings"]["prompt_per_second"]

            # Save snapshot
            t_save = time.perf_counter()
            rs = client.post(f"{URL}/slots/0?action=save", json={"filename": snap_name})
            rs.raise_for_status()
            save_s = time.perf_counter() - t_save
            save_info = rs.json()

            # Follow-up on warm in-memory slot (reference output)
            rf_ref = client.post(f"{URL}/completion", json={
                "prompt": full_prompt, "n_predict": 96, "temperature": 0.0, "n_probs": 1, "cache_prompt": True
            })
            rf_ref.raise_for_status()
            ref_d = rf_ref.json()
            ref_toks = [x["id"] for x in ref_d.get("completion_probabilities", [])]
            ref_text = ref_d.get("content", "")
        mem1 = wd1.finalize()
    finally:
        stop_server(proc)

    snap_mib = snap_path.stat().st_size / (1024 ** 2) if snap_path.exists() else 0.0
    print(f"[snapshot] Phase 1: prompt_n={prompt_n} cold={cold_prefill_s:.2f}s ({cold_prefill_tps:.1f} t/s) save={save_s:.3f}s size={snap_mib:.2f} MiB core={SHARD1_GIB+mem1['peak_phys_footprint_gib']:.3f} GiB", flush=True)

    # Phase 2: Fresh server + NVMe restore + follow-up
    proc2, start2_s = start_server("snap_phase2.log", use_mtp=False)
    try:
        wd2 = Watchdog(proc2.pid, limit_gib=12.0, interval=0.2)
        wd2.record("idle")
        with httpx.Client(trust_env=False, timeout=300.0) as client:
            t_res = time.perf_counter()
            rr = client.post(f"{URL}/slots/0?action=restore", json={"filename": snap_name})
            rr.raise_for_status()
            restore_s = time.perf_counter() - t_res
            restore_info = rr.json()

            t_f = time.perf_counter()
            rf = client.post(f"{URL}/completion", json={
                "prompt": full_prompt, "n_predict": 96, "temperature": 0.0, "n_probs": 1, "cache_prompt": True
            })
            rf.raise_for_status()
            followup_s = time.perf_counter() - t_f
            res_d = rf.json()
            res_toks = [x["id"] for x in res_d.get("completion_probabilities", [])]
            res_text = res_d.get("content", "")
            n_cached = res_d.get("timings", {}).get("cache_n")
            n_eval = res_d.get("timings", {}).get("prompt_n")
        mem2 = wd2.finalize()
    finally:
        stop_server(proc2)

    n_cmp = min(len(ref_toks), len(res_toks))
    match = sum(1 for a, b in zip(ref_toks[:n_cmp], res_toks[:n_cmp]) if a == b)
    speedup = cold_prefill_s / max(restore_s, 1e-6)
    summary = {
        "prompt_n": prompt_n,
        "snapshot_mib": round(snap_mib, 2),
        "cold_start_s": start1_s,
        "warm_start_s": start2_s,
        "cold_prefill_s": round(cold_prefill_s, 3),
        "cold_prefill_tps": round(cold_prefill_tps, 2),
        "save_s": round(save_s, 3),
        "restore_s": round(restore_s, 3),
        "restore_speedup_x": round(speedup, 1),
        "followup_total_s": round(followup_s, 3),
        "followup_cache_n": n_cached,
        "followup_prompt_n": n_eval,
        "parity": f"{match}/{n_cmp} ({100.0*match/max(n_cmp,1):.1f}%)",
        "exact_text": ref_text == res_text,
        "phase1_core_gib": round(SHARD1_GIB + mem1["peak_phys_footprint_gib"], 3),
        "phase2_core_gib": round(SHARD1_GIB + mem2["peak_phys_footprint_gib"], 3),
        "phase2_rss_gib": mem2["peak_resident_gib"],
        "swap_delta_mb": max(mem1["swap_delta_mb"], mem2["swap_delta_mb"]),
        "save_info": save_info,
        "restore_info": restore_info,
    }
    out_p = ROOT / "bench/results/prefix_snapshot_64k.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[snapshot] Phase 2: restore={restore_s:.3f}s ({speedup:.1f}x faster!), cache_n={n_cached}, prompt_n={n_eval}, parity={summary['parity']}, exact={summary['exact_text']}, core={summary['phase2_core_gib']:.3f} GiB, rss={summary['phase2_rss_gib']:.3f} GiB, swap={summary['swap_delta_mb']}MB", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
