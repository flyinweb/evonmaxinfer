#!/usr/bin/env python3
"""Measure 64K-context logit fidelity (Top-1, Top-5, mean KL divergence) vs f16 KV.

Uses llama-server's `/completion` endpoint with `n_probs=20` and `temperature=0`
over a deterministic teacher-forced suffix following a real 64K code prefix.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import httpx
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pi_agent_bench import build_repo_context


def fetch_token_probs(
    base_url: str,
    prompt: str,
    n_predict: int = 32,
    n_probs: int = 20,
    timeout_s: float = 600.0,
) -> list[dict]:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "n_probs": n_probs,
        "cache_prompt": True,
        "stream": False,
    }
    with httpx.Client(trust_env=False, timeout=httpx.Timeout(timeout_s, connect=30.0)) as client:
        r = client.post(f"{base_url}/completion", json=payload)
        r.raise_for_status()
        d = r.json()
    return d.get("completion_probabilities", [])


def compare_distributions(ref: list[dict], cand: list[dict]) -> dict:
    n = min(len(ref), len(cand))
    if n == 0:
        return {"steps": 0, "top1_agree": 0.0, "top5_overlap": 0.0, "mean_kl_top20": None}
    top1 = 0
    top5_sum = 0.0
    kl_sum = 0.0
    first_diverge = None
    eps = 1e-12
    for i in range(n):
        rp = ref[i].get("top_logprobs") or ref[i].get("top_probs") or ref[i].get("probs") or []
        cp = cand[i].get("top_logprobs") or cand[i].get("top_probs") or cand[i].get("probs") or []
        if not rp or not cp:
            continue
        def _prob(x: dict) -> float:
            if "logprob" in x:
                return max(math.exp(float(x["logprob"])), eps)
            return max(float(x.get("prob", 0.0)), eps)
        r_map = {x["id"]: _prob(x) for x in rp}
        c_map = {x["id"]: _prob(x) for x in cp}
        r_top1 = rp[0]["id"]
        c_top1 = cp[0]["id"]
        if r_top1 == c_top1:
            top1 += 1
        elif first_diverge is None:
            first_diverge = i
        r5 = {x["id"] for x in rp[:5]}
        c5 = {x["id"] for x in cp[:5]}
        top5_sum += len(r5 & c5) / max(len(r5), 1)
        # Forward KL(ref || cand) restricted to union of top-20 tokens (renormalized)
        keys = set(r_map) | set(c_map)
        rz = sum(r_map.get(k, eps) for k in keys)
        cz = sum(c_map.get(k, eps) for k in keys)
        kl = sum((r_map.get(k, eps) / rz) * math.log((r_map.get(k, eps) / rz) / (c_map.get(k, eps) / cz)) for k in keys)
        kl_sum += max(0.0, kl)
    return {
        "steps": n,
        "top1_agree": round(top1 / n, 4),
        "top5_overlap": round(top5_sum / n, 4),
        "mean_kl_top20": round(kl_sum / n, 6),
        "first_diverge_step": first_diverge,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18888")
    ap.add_argument("--repo-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--target-tokens", type=int, default=65536)
    ap.add_argument("--n-predict", type=int, default=32)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compare-ref", type=Path, default=None)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(args.tokenizer))
    if hasattr(tok, "compile") and not hasattr(tok, "encode"):
        tok = tok.compile()
    ctx, n_toks = build_repo_context(args.repo_dir, tok, target_tokens=args.target_tokens)
    prompt = (
        ctx
        + "\n\n// Summarize the bug in src/pi_cache_guard.rs and give the exact fixed line:\n"
        "pub fn available_for_experts(&self) -> usize {\n    "
    )
    print(f"[fidelity] Sending {n_toks:,} token prefix + suffix, n_predict={args.n_predict} ...")
    probs = fetch_token_probs(args.base_url, prompt, n_predict=args.n_predict, n_probs=20)
    res = {
        "prompt_tokens_est": n_toks,
        "n_predict": args.n_predict,
        "completion_probabilities": probs,
        "generated_text": "".join(p.get("token", p.get("content", "")) for p in probs),
    }
    if args.compare_ref and args.compare_ref.exists():
        ref = json.loads(args.compare_ref.read_text(encoding="utf-8"))
        metrics = compare_distributions(ref["completion_probabilities"], probs)
        res["vs_ref"] = metrics
        print(f"[fidelity] vs {args.compare_ref.name}: {metrics}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[fidelity] Saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
