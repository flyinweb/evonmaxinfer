#!/usr/bin/env python3
"""Fast self-evolution A/B gate for MemoryLake-Agent-IQ1 (16GB MacBook budget).

Runs 16K real-code prefill + 192-token greedy decode in two modes:
  1) target_only (exact parity + chunked prefill 0..4K vs 4K..16K)
  2) mtp         (--spec-type draft-mtp --spec-draft-n-max 4 -ctkd q4_0 -ctvd q4_0)

Appends a structured JSONL row to bench/results/evolution_log.jsonl and prints
deltas vs a reference wave tag (default: wave0_baseline).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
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
REPO_DIR = ROOT / "inferrax"
LOG_JSONL = ROOT / "bench/results/evolution_log.jsonl"
TOKENS_DIR = ROOT / "bench/results/evolve_tokens"
PORT = 18893
URL = f"http://127.0.0.1:{PORT}"
SHARD1_GIB = 10_131_267_680 / (1024 ** 3)

BASE_ENV = {
    "EVON_KV_HADAMARD": "1",
    "EVONINFER_PLE_MIB": "64",
    "EVONINFER_PLE_LOOKAHEAD": "1",
    "EVON_PLE_FUSED_GATE": "1",
    "EVON_PLE_COMPACT": "1",
    "EVON_PLE_JOIN_TAIL": "1",
}

BASE_ARGS = [
    "--model", MODEL,
    "--alias", "evolve",
    "--host", "127.0.0.1",
    "--port", str(PORT),
    "--ctx-size", "32768",
    "--parallel", "1",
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
    "-b", "2048",
    "-ub", "1024",
]


def parse_prefill_chunks(log_text: str) -> dict:
    # Matches: prompt processing, n_tokens =   4096, progress = 0.25, t =   3.83 s / 1069.26 tokens per second
    pat = re.compile(r"prompt processing,\s*n_tokens\s*=\s*(\d+).*?t\s*=\s*([0-9.]+)\s*s\s*/\s*([0-9.]+)\s*tokens")
    points = []
    for m in pat.finditer(log_text):
        points.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    res: dict = {"points": points}
    # Compute 0..4K and 4K..max chunk rates
    if points:
        for n, t, tps in points:
            if n <= 4096:
                res["chunk_0_4k_tps"] = round(tps, 2)
                t4, n4 = t, n
        # Pick last point >= 8192 after 4096
        p4 = next((p for p in points if p[0] >= 4096), None)
        plast = points[-1] if points else None
        if p4 and plast and plast[0] > p4[0] and plast[1] > p4[1]:
            res["chunk_4k_end_tps"] = round((plast[0] - p4[0]) / (plast[1] - p4[1]), 2)
        if len(points) >= 2:
            # Incremental speed per step
            inc = []
            for (n0, t0, _), (n1, t1, _) in zip(points, points[1:]):
                if n1 > n0 and t1 > t0:
                    inc.append({"range": f"{n0}..{n1}", "tps": round((n1 - n0) / (t1 - t0), 1)})
            res["increments"] = inc
    return res


def run_one(tag: str, mode: str, extra_args: list[str], extra_env: dict[str, str], prompt: str, n_predict: int, keep_log: bool = False) -> dict:
    env = os.environ.copy()
    env.update(BASE_ENV)
    env.update(extra_env)
    log_path = ROOT / "bench/results" / f"ev_{tag}_{mode}.log"
    argv = [BINARY, *BASE_ARGS, *extra_args]
    t_launch = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(argv, env=env, stdout=logf, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(trust_env=False, timeout=300.0) as client:
                startup_s = None
                while time.perf_counter() - t_launch < 120:
                    if proc.poll() is not None:
                        err = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
                        return {"mode": mode, "ok": False, "error": f"rc={proc.returncode}: {err}"}
                    try:
                        if client.get(f"{URL}/health", timeout=2.0).status_code == 200:
                            startup_s = round(time.perf_counter() - t_launch, 3)
                            break
                    except Exception:
                        pass
                    time.sleep(0.2)
                else:
                    return {"mode": mode, "ok": False, "error": "health timeout"}

                wd = Watchdog(proc.pid, limit_gib=12.0, interval=0.2)
                wd.record("idle")
                t_req = time.perf_counter()
                r = client.post(
                    f"{URL}/completion",
                    json={
                        "prompt": prompt,
                        "n_predict": n_predict,
                        "temperature": 0.0,
                        "n_probs": 5,
                        "cache_prompt": False,
                    },
                    timeout=300.0,
                )
            elapsed = time.perf_counter() - t_req
            wd.record("done")
            if r.status_code != 200:
                return {"mode": mode, "ok": False, "error": f"HTTP {r.status_code}: {r.text[:400]}"}
            d = r.json()
            mem = wd.finalize()
            tim = d.get("timings") or {}
            probs = d.get("completion_probabilities") or []

            # Save token IDs and top-5 logprobs for exact parity checks
            TOKENS_DIR.mkdir(parents=True, exist_ok=True)
            tok_data = []
            for p in probs:
                tok_data.append({
                    "id": p.get("id"),
                    "top": [
                        {"id": x.get("id"), "lp": round(float(x.get("logprob", 0.0)), 6)}
                        for x in (p.get("top_logprobs") or [])[:5]
                    ],
                })
            (TOKENS_DIR / f"{tag}_{mode}.json").write_text(json.dumps(tok_data), encoding="utf-8")

            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            chunks = parse_prefill_chunks(log_text)
            evon_lines = [ln.strip() for ln in log_text.splitlines() if "evon-sparse-mma" in ln or "evon-had" in ln]

            return {
                "mode": mode,
                "ok": True,
                "startup_s": startup_s,
                "elapsed_s": round(elapsed, 3),
                "prompt_n": tim.get("prompt_n"),
                "prefill_tps": round(float(tim.get("prompt_per_second") or 0.0), 2),
                "chunk_0_4k_tps": chunks.get("chunk_0_4k_tps"),
                "chunk_4k_end_tps": chunks.get("chunk_4k_end_tps"),
                "prefill_increments": chunks.get("increments", []),
                "predicted_n": tim.get("predicted_n") or len(probs),
                "decode_tps": round(float(tim.get("predicted_per_second") or 0.0), 2),
                "draft_n": tim.get("draft_n"),
                "draft_n_accepted": tim.get("draft_n_accepted"),
                "dirty_peak_gib": mem["peak_phys_footprint_gib"],
                "active_core_gib": round(SHARD1_GIB + mem["peak_phys_footprint_gib"], 3),
                "peak_rss_gib": mem["peak_resident_gib"],
                "swap_delta_mb": mem["swap_delta_mb"],
                "evon_lines": evon_lines,
                "content_head": d.get("content", "")[:200],
            }
        except Exception as e:
            return {"mode": mode, "ok": False, "error": str(e)}
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            if not keep_log and log_path.exists():
                pass  # keep compact logs for debugging


def compare_tokens(ref_tag: str, cur_tag: str, mode: str) -> dict:
    ref_p = TOKENS_DIR / f"{ref_tag}_{mode}.json"
    cur_p = TOKENS_DIR / f"{cur_tag}_{mode}.json"
    if not ref_p.exists() or not cur_p.exists():
        return {"available": False}
    ref = json.loads(ref_p.read_text(encoding="utf-8"))
    cur = json.loads(cur_p.read_text(encoding="utf-8"))
    n = min(len(ref), len(cur))
    match = sum(1 for a, b in zip(ref[:n], cur[:n]) if a["id"] == b["id"])
    max_lp_diff = 0.0
    kld_sum = 0.0
    kld_n = 0
    for a, b in zip(ref[:n], cur[:n]):
        if a["id"] != b["id"]:
            break
        at = {x["id"]: x["lp"] for x in a["top"]}
        bt = {x["id"]: x["lp"] for x in b["top"]}
        common = set(at) & set(bt)
        for tid in common:
            max_lp_diff = max(max_lp_diff, abs(at[tid] - bt[tid]))
        if common:
            # approximate truncated top-5 KLD on matching prefix
            for tid, lp_a in at.items():
                if tid in bt:
                    pa = math.exp(max(lp_a, -30.0))
                    kld_sum += pa * (lp_a - bt[tid])
            kld_n += 1
    return {
        "available": True,
        "match": match,
        "total": n,
        "match_pct": round(100.0 * match / max(n, 1), 1),
        "first_diverge_step": next((i for i, (a, b) in enumerate(zip(ref[:n], cur[:n])) if a["id"] != b["id"]), None),
        "prefix_max_lp_diff": round(max_lp_diff, 5),
        "prefix_mean_kld": round(kld_sum / max(kld_n, 1), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ref", default="wave0_baseline")
    ap.add_argument("--note", default="")
    ap.add_argument("--modes", default="target_only,mtp")
    ap.add_argument("--n-predict", type=int, default=192)
    ap.add_argument("--mtp-draft-max", type=int, default=4)
    ap.add_argument("--mtp-p-min", type=float, default=0.0)
    ap.add_argument("--mtp-extra", action="append", default=[])
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()

    extra_env = {}
    for kv in args.env:
        k, v = kv.split("=", 1)
        extra_env[k] = v

    tok = load_tokenizer(TOKENIZER)
    ctx_16k, n_toks = build_repo_context(REPO_DIR, tok, target_tokens=16384)
    prompt = (
        ctx_16k
        + "\n\n// pi refactor task: copy the exact `SlabBudgetGuard` implementation from `src/pi_cache_guard.rs` above, "
        "fix `saturating_add` -> `saturating_sub`, and add `pub fn utilization(&self) -> f64`:\n```rust\n"
    )
    print(f"[evolve] tag={args.tag} prompt_tokens~={n_toks} modes={args.modes}", flush=True)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    results = {}
    for mode in modes:
        m_args = list(args.extra_arg)
        if mode == "mtp":
            m_args += [
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(args.mtp_draft_max),
                "--spec-draft-p-min", str(args.mtp_p_min),
                "--spec-draft-type-k", "q4_0",
                "--spec-draft-type-v", "q4_0",
                *args.mtp_extra,
            ]
        r = run_one(args.tag, mode, m_args, extra_env, prompt, args.n_predict)
        if r["ok"] and args.ref != args.tag:
            r["parity_vs_ref"] = compare_tokens(args.ref, args.tag, mode)
        if r["ok"] and mode == "mtp" and "target_only" in results and results["target_only"].get("ok"):
            r["parity_vs_target"] = compare_tokens(args.tag, args.tag, "target_only") if False else None
        results[mode] = r
        if r["ok"]:
            acc = ""
            if r.get("draft_n"):
                acc = f" acc={r['draft_n_accepted']}/{r['draft_n']} ({100*(r['draft_n_accepted'] or 0)/r['draft_n']:.1f}%)"
            par = ""
            if r.get("parity_vs_ref", {}).get("available"):
                pv = r["parity_vs_ref"]
                par = f" parity={pv['match']}/{pv['total']}({pv['match_pct']}%) dLP={pv['prefix_max_lp_diff']}"
            print(
                f"  [{mode:11s}] start={r['startup_s']:.2f}s  "
                f"pre={r['prefill_tps']:6.2f} (0-4k:{r.get('chunk_0_4k_tps')} 4k+:{r.get('chunk_4k_end_tps')})  "
                f"dec={r['decode_tps']:6.2f} t/s  "
                f"dirty={r['dirty_peak_gib']:.3f} core={r['active_core_gib']:.3f} rss={r['peak_rss_gib']:.3f} GiB  "
                f"swapΔ={r['swap_delta_mb']}MB{acc}{par}",
                flush=True,
            )
            if r.get("evon_lines"):
                print(f"    log: {' | '.join(r['evon_lines'][:4])}", flush=True)
        else:
            print(f"  [{mode:11s}] FAIL: {r['error'][:300]}", flush=True)

    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tag": args.tag,
        "ref": args.ref,
        "note": args.note,
        "env": extra_env,
        "results": results,
    }
    if not args.no_log:
        LOG_JSONL.parent.mkdir(parents=True, exist_ok=True)
        with LOG_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"[evolve] Appended to {LOG_JSONL}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
