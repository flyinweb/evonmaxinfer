#!/usr/bin/env python3
"""Live end-to-end verification of concurrency control, priority queue, and multi-user/multi-key auth.

Runs against compiled Rust `evonmaxinfer-server` bridged to the real Qwen4-35B-A3B (`MemoryLake-Agent-IQ1`)
Metal sidecar (`--parallel 1`, `-c 82944`, HyperHadamard Q4 KV, QSA SelectionVector, EVHC/EVBA, thin-dense).

Checks (MK1-MK6):
  MK1: Unauthenticated `/v1/models` and `/v1/chat/completions` return HTTP 401.
  MK2: Admin issues `evk_` keys for `alice` and `bob`; on-disk keys file holds digests only (zero plaintext).
  MK3: User key attempting `/admin/keys` and `/admin/usage` returns HTTP 403.
  MK4: 4 simultaneous real Qwen4-35B requests (2 alice, 2 bob) with `max_concurrent=1, max_queue_depth=2`:
       exactly 3 return 200 OK (FIFO queued) and 1 fails fast with HTTP 429 (`queue_full`, `Retry-After: 1`).
  MK5: `/admin/usage` and `/metrics` report exact per-user/per-key stats, active=0, queued=0, rejected=1,
       Active Core <= 12.0 GiB, and Swap Delta == 0.0 MB.
  MK6: Admin revokes `alice`'s key -> `alice` immediately gets 401 while `bob` still succeeds with 200 OK.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

SHARD1_BYTES = 10_131_267_680
MODEL_ALIAS = "qwen4-35b-a3b-iq1"


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "{" in line:
            continue
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


def wait_health(url: str, proc: subprocess.Popen[Any] | None = None, timeout_s: float = 120.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    with httpx.Client(trust_env=False, timeout=5.0) as client:
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"process exited early with code {proc.returncode} while waiting for {url}/health")
            try:
                r = client.get(f"{url}/health")
                if r.status_code == 200:
                    return r.json()
                last_err = f"HTTP {r.status_code}"
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
            time.sleep(0.5)
    raise RuntimeError(f"timed out waiting for {url}/health ({last_err})")


def stop_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001
        proc.kill()
        proc.wait(timeout=5)


def start_sidecar(llama_bin: str, model_path: str, archive_path: str | None, port: int) -> subprocess.Popen[Any]:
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
    })
    if archive_path and Path(archive_path).exists():
        env["EVON_METAL_ARCHIVE_PATH"] = archive_path
    cmd = [
        llama_bin,
        "--model", model_path,
        "--alias", MODEL_ALIAS,
        "--host", "127.0.0.1",
        "--port", str(port),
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
        "--reasoning", "off",
    ]
    return subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def start_rust_server(
    rust_bin: str,
    sidecar_url: str,
    port: int,
    admin_key: str,
    keys_file: Path,
) -> subprocess.Popen[Any]:
    cmd = [
        rust_bin,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--model", MODEL_ALIAS,
        "--sidecar-url", sidecar_url,
        "--max-concurrent", "1",
        "--max-queue-depth", "2",
        "--queue-timeout-ms", "60000",
        "--admin-key", admin_key,
        "--keys-file", str(keys_file),
        "--active-shard-bytes", str(SHARD1_BYTES),
    ]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


async def run_checks(base: str, admin_key: str, keys_file: Path, sidecar_pid: int | None) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    admin_hdr = {"Authorization": f"Bearer {admin_key}"}

    async with httpx.AsyncClient(trust_env=False, timeout=90.0) as client:
        # MK1: Unauthenticated requests rejected with 401
        t0 = time.perf_counter()
        r_m = await client.get(f"{base}/v1/models")
        r_c = await client.post(
            f"{base}/v1/chat/completions",
            json={"model": MODEL_ALIAS, "messages": [{"role": "user", "content": "hi"}]},
        )
        ok1 = r_m.status_code == 401 and r_c.status_code == 401
        cases.append({
            "id": "MK1",
            "name": "unauthenticated_rejected_401",
            "passed": ok1,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "detail": f"models={r_m.status_code} chat={r_c.status_code}",
        })

        # MK2: Admin issues keys for alice and bob; disk file has zero plaintext
        t0 = time.perf_counter()
        ra = await client.post(f"{base}/admin/keys", headers=admin_hdr, json={"name": "alice-ide", "user_id": "alice"})
        rb = await client.post(f"{base}/admin/keys", headers=admin_hdr, json={"name": "bob-cli", "user_id": "bob"})
        alice = ra.json()
        bob = rb.json()
        disk_text = keys_file.read_text(encoding="utf-8") if keys_file.exists() else ""
        ok2 = (
            ra.status_code == 201
            and rb.status_code == 201
            and alice["key"].startswith("evk_")
            and bob["key"].startswith("evk_")
            and "evk_" not in disk_text
            and alice["key"] not in disk_text
            and bob["key"] not in disk_text
        )
        cases.append({
            "id": "MK2",
            "name": "admin_issue_keys_digest_only_persistence",
            "passed": ok2,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "detail": f"status={ra.status_code}/{rb.status_code} prefix_ok={alice['key'].startswith('evk_')} plaintext_on_disk={'evk_' in disk_text}",
        })

        alice_hdr = {"Authorization": f"Bearer {alice['key']}"}
        bob_hdr = {"Authorization": f"Bearer {bob['key']}"}

        # MK3: User key forbidden on /admin/*
        t0 = time.perf_counter()
        rk = await client.get(f"{base}/admin/keys", headers=alice_hdr)
        ru = await client.get(f"{base}/admin/usage", headers=alice_hdr)
        ok3 = rk.status_code == 403 and ru.status_code == 403
        cases.append({
            "id": "MK3",
            "name": "user_key_forbidden_on_admin_403",
            "passed": ok3,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "detail": f"admin_keys={rk.status_code} admin_usage={ru.status_code}",
        })

        # MK4: 4 simultaneous real Qwen4-35B requests (max_concurrent=1, max_queue_depth=2)
        async def send_one(label: str, hdr: dict[str, str], prompt: str) -> dict[str, Any]:
            st = time.perf_counter()
            r = await client.post(
                f"{base}/v1/chat/completions",
                headers=hdr,
                json={
                    "model": MODEL_ALIAS,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 24,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            dt = time.perf_counter() - st
            return {
                "label": label,
                "status": r.status_code,
                "elapsed_s": round(dt, 3),
                "queue_wait_ms": r.headers.get("x-evon-queue-wait-ms"),
                "retry_after": r.headers.get("retry-after"),
                "body": r.json(),
            }

        t0 = time.perf_counter()
        burst = await asyncio.gather(
            send_one("alice-1", alice_hdr, "Reply with the single word: ALPHA"),
            send_one("bob-1", bob_hdr, "Reply with the single word: BETA"),
            send_one("alice-2", alice_hdr, "Reply with the single word: GAMMA"),
            send_one("bob-2", bob_hdr, "Reply with the single word: DELTA"),
        )
        ok_items = [b for b in burst if b["status"] == 200]
        rej_items = [b for b in burst if b["status"] == 429]
        waits = [int(b["queue_wait_ms"] or "0") for b in ok_items]
        nonempty = all(bool(b["body"]["choices"][0]["message"].get("content", "").strip()) for b in ok_items)
        ok4 = (
            len(ok_items) == 3
            and len(rej_items) == 1
            and nonempty
            and rej_items[0]["retry_after"] == "1"
            and rej_items[0]["body"]["error"]["code"] == "queue_full"
            and max(waits) > 0
        )
        cases.append({
            "id": "MK4",
            "name": "live_burst_3_fifo_ok_1_fast_429",
            "passed": ok4,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "detail": (
                f"ok={len(ok_items)} rejected_429={len(rej_items)} "
                f"queue_waits_ms={sorted(waits)} "
                f"rej_code={rej_items[0]['body']['error']['code'] if rej_items else None}"
            ),
        })

        # MK5: Usage report, Prometheus metrics & memory budget check
        t0 = time.perf_counter()
        usage_r = await client.get(f"{base}/admin/usage", headers=admin_hdr)
        metrics_r = await client.get(f"{base}/metrics")
        usage_json = usage_r.json()
        m = parse_metrics(metrics_r.text)
        active_core_gib = m.get("evon_active_core_gib", 99.0)
        swap_mb = m.get("evon_swap_delta_mb", 999.0)

        # Measure sidecar footprint when available on macOS via ps rss (advisory check).
        sidecar_rss_gib = None
        if sidecar_pid is not None:
            try:
                out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(sidecar_pid)], text=True).strip()
                if out:
                    sidecar_rss_gib = round(int(out) / (1024 * 1024), 3)
            except Exception:  # noqa: BLE001
                sidecar_rss_gib = None

        ok5 = (
            usage_r.status_code == 200
            and usage_json["usage"]["active_keys"] == 2
            and len(usage_json["usage"]["users"]) == 2
            and m.get("evon_requests_active") == 0.0
            and m.get("evon_requests_queued") == 0.0
            and m.get("evon_requests_rejected_queue_full_total") == 1.0
            and active_core_gib <= 12.0
            and swap_mb == 0.0
        )
        cases.append({
            "id": "MK5",
            "name": "usage_metrics_and_memory_budget",
            "passed": ok5,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "detail": (
                f"active_keys={usage_json['usage']['active_keys']} "
                f"users={len(usage_json['usage']['users'])} "
                f"active={m.get('evon_requests_active')} "
                f"queued={m.get('evon_requests_queued')} "
                f"rejected={m.get('evon_requests_rejected_queue_full_total')} "
                f"server_core_gib={active_core_gib:.3f} swap_mb={swap_mb:.2f} "
                f"sidecar_rss_gib={sidecar_rss_gib}"
            ),
        })

        # MK6: Revoke alice -> alice 401, bob still 200
        t0 = time.perf_counter()
        rd = await client.delete(f"{base}/admin/keys/{alice['id']}", headers=admin_hdr)
        ra_after = await client.get(f"{base}/v1/models", headers=alice_hdr)
        rb_after = await client.get(f"{base}/v1/models", headers=bob_hdr)
        ok6 = rd.status_code == 200 and ra_after.status_code == 401 and rb_after.status_code == 200
        cases.append({
            "id": "MK6",
            "name": "key_revocation_isolates_tenant",
            "passed": ok6,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "detail": f"revoke={rd.status_code} alice_after={ra_after.status_code} bob_after={rb_after.status_code}",
        })

    passed_n = sum(1 for c in cases if c["passed"])
    return {
        "pipeline": "client -> Rust evonmaxinfer-server (queue + multi-key) -> llama-server (Qwen4-35B-A3B MemoryLake-Agent-IQ1)",
        "max_concurrent": 1,
        "max_queue_depth": 2,
        "passed": passed_n,
        "total": len(cases),
        "pass_rate": round(passed_n / len(cases), 4),
        "usage_snapshot": usage_json,
        "metrics_snapshot": {
            "evon_requests_active": m.get("evon_requests_active"),
            "evon_requests_queued": m.get("evon_requests_queued"),
            "evon_requests_peak_outstanding": m.get("evon_requests_peak_outstanding"),
            "evon_requests_rejected_queue_full_total": m.get("evon_requests_rejected_queue_full_total"),
            "evon_queue_wait_ms_total": m.get("evon_queue_wait_ms_total"),
            "evon_auth_denied_total": m.get("evon_auth_denied_total"),
            "evon_auth_forbidden_total": m.get("evon_auth_forbidden_total"),
            "evon_active_core_gib": active_core_gib,
            "evon_swap_delta_mb": swap_mb,
        },
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rust-bin", default="./target/release/evonmaxinfer-server")
    parser.add_argument("--sidecar-url", default="")
    parser.add_argument("--llama-bin", default="")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--archive-path", default="")
    parser.add_argument("--sidecar-port", type=int, default=18192)
    parser.add_argument("--server-port", type=int, default=18193)
    parser.add_argument("--out", default="experiments/data/concurrency_multikey_eval.json")
    args = parser.parse_args()

    sidecar_proc: subprocess.Popen[Any] | None = None
    rust_proc: subprocess.Popen[Any] | None = None
    admin_key = "evon-live-verify-owner-token"

    with tempfile.TemporaryDirectory() as tmp:
        keys_file = Path(tmp) / "keys.json"
        try:
            sidecar_url = args.sidecar_url
            if not sidecar_url:
                if not args.llama_bin or not args.model_path:
                    raise SystemExit("provide --sidecar-url or both --llama-bin and --model-path")
                sidecar_proc = start_sidecar(args.llama_bin, args.model_path, args.archive_path or None, args.sidecar_port)
                sidecar_url = f"http://127.0.0.1:{args.sidecar_port}"
                wait_health(sidecar_url, proc=sidecar_proc, timeout_s=120.0)

            rust_proc = start_rust_server(args.rust_bin, sidecar_url, args.server_port, admin_key, keys_file)
            base = f"http://127.0.0.1:{args.server_port}"
            wait_health(base, proc=rust_proc, timeout_s=30.0)

            report = asyncio.run(run_checks(base, admin_key, keys_file, sidecar_proc.pid if sidecar_proc else None))
        finally:
            stop_proc(rust_proc)
            stop_proc(sidecar_proc)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for c in report["cases"]:
        print(f"  [{c['id']}] {'PASS' if c['passed'] else 'FAIL'} ({c['elapsed_s']:.2f}s) — {c['detail']}")
    print(f"\n[concurrency_multikey_eval] {report['passed']}/{report['total']} PASSED -> {out_path}")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
