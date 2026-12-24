#!/usr/bin/env python3
"""Exact macOS physical memory footprint watchdog using libproc proc_pid_rusage.

Tracks `ri_phys_footprint` (which includes Metal GPU allocated/wired buffers on
Apple Silicon) at sub-millisecond cost without sudo, plus `vm.swapusage` deltas.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

RUSAGE_INFO_V4 = 4
GIB = 1024 ** 3
MIB = 1024 ** 2


class RUsageInfoV4(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        ("ri_user_time", ctypes.c_uint64),
        ("ri_system_time", ctypes.c_uint64),
        ("ri_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_interrupt_wkups", ctypes.c_uint64),
        ("ri_pageins", ctypes.c_uint64),
        ("ri_wired_size", ctypes.c_uint64),
        ("ri_resident_size", ctypes.c_uint64),
        ("ri_phys_footprint", ctypes.c_uint64),
        ("ri_proc_start_abstime", ctypes.c_uint64),
        ("ri_proc_exit_abstime", ctypes.c_uint64),
        ("ri_child_user_time", ctypes.c_uint64),
        ("ri_child_system_time", ctypes.c_uint64),
        ("ri_child_pkg_idle_wkups", ctypes.c_uint64),
        ("ri_child_interrupt_wkups", ctypes.c_uint64),
        ("ri_child_pageins", ctypes.c_uint64),
        ("ri_child_elapsed_abstime", ctypes.c_uint64),
        ("ri_diskio_bytesread", ctypes.c_uint64),
        ("ri_diskio_byteswritten", ctypes.c_uint64),
        ("ri_cpu_time_qos_default", ctypes.c_uint64),
        ("ri_cpu_time_qos_maintenance", ctypes.c_uint64),
        ("ri_cpu_time_qos_background", ctypes.c_uint64),
        ("ri_cpu_time_qos_utility", ctypes.c_uint64),
        ("ri_cpu_time_qos_legacy", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_initiated", ctypes.c_uint64),
        ("ri_cpu_time_qos_user_interactive", ctypes.c_uint64),
        ("ri_billed_system_time", ctypes.c_uint64),
        ("ri_serviced_system_time", ctypes.c_uint64),
        ("ri_logical_writes", ctypes.c_uint64),
        ("ri_lifetime_max_phys_footprint", ctypes.c_uint64),
        ("ri_interval_max_phys_footprint", ctypes.c_uint64),
        ("ri_runnable_time", ctypes.c_uint64),
        ("ri_instructions", ctypes.c_uint64),
        ("ri_cycles", ctypes.c_uint64),
        ("ri_billed_energy", ctypes.c_uint64),
        ("ri_serviced_energy", ctypes.c_uint64),
        ("ri_neural_footprint", ctypes.c_uint64),
        ("ri_lifetime_max_neural_footprint", ctypes.c_uint64),
        # Pad generously for newer macOS versions
        ("_pad", ctypes.c_uint64 * 16),
    ]


_libproc = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib")
_proc_pid_rusage = _libproc.proc_pid_rusage
_proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
_proc_pid_rusage.restype = ctypes.c_int


def sample_pid(pid: int) -> dict | None:
    info = RUsageInfoV4()
    rc = _proc_pid_rusage(pid, RUSAGE_INFO_V4, ctypes.byref(info))
    if rc != 0:
        return None
    return {
        "phys_footprint_bytes": int(info.ri_phys_footprint),
        "lifetime_max_phys_footprint_bytes": int(info.ri_lifetime_max_phys_footprint),
        "resident_bytes": int(info.ri_resident_size),
        "wired_bytes": int(info.ri_wired_size),
        "pageins": int(info.ri_pageins),
        "diskio_read_bytes": int(info.ri_diskio_bytesread),
        "diskio_write_bytes": int(info.ri_diskio_byteswritten),
    }


def get_swap_used_bytes() -> int:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    m = re.search(r"used\s*=\s*([0-9.]+)([KMGT]?)", out)
    if not m:
        return 0
    val = float(m.group(1))
    unit = m.group(2)
    mult = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}[unit]
    return int(round(val * mult))


class Watchdog:
    """In-process helper that can also be used by benchmark scripts directly."""

    def __init__(self, pid: int, limit_gib: float = 12.0, interval: float = 0.2):
        self.pid = pid
        self.limit_gib = limit_gib
        self.interval = interval
        self.samples: list[dict] = []
        self.start_swap = get_swap_used_bytes()
        self.end_swap = self.start_swap
        self.start_disk_read = 0
        self.end_disk_read = 0

    def record(self, phase: str = "") -> dict | None:
        s = sample_pid(self.pid)
        if s is None:
            return None
        if not self.samples:
            self.start_disk_read = s["diskio_read_bytes"]
        self.end_disk_read = s["diskio_read_bytes"]
        s["ts"] = time.time()
        s["phase"] = phase
        self.samples.append(s)
        return s

    def finalize(self) -> dict:
        self.end_swap = get_swap_used_bytes()
        swap_delta_bytes = max(0, self.end_swap - self.start_swap)
        if not self.samples:
            return {
                "samples": 0,
                "peak_phys_footprint_gib": 0.0,
                "lifetime_max_phys_footprint_gib": 0.0,
                "avg_phys_footprint_gib": 0.0,
                "peak_resident_gib": 0.0,
                "diskio_read_gib": 0.0,
                "swap_start_mb": round(self.start_swap / MIB, 2),
                "swap_end_mb": round(self.end_swap / MIB, 2),
                "swap_delta_mb": round(swap_delta_bytes / MIB, 2),
                "limit_gib": self.limit_gib,
                "passed_12gb_cap": False,
            }
        peak = max(s["phys_footprint_bytes"] for s in self.samples)
        lmax = max(s["lifetime_max_phys_footprint_bytes"] for s in self.samples)
        avg = sum(s["phys_footprint_bytes"] for s in self.samples) / len(self.samples)
        peak_res = max(s["resident_bytes"] for s in self.samples)
        disk_read = max(0, self.end_disk_read - self.start_disk_read)
        peak_gib = peak / GIB
        lmax_gib = lmax / GIB
        return {
            "samples": len(self.samples),
            "peak_phys_footprint_gib": round(peak_gib, 4),
            "lifetime_max_phys_footprint_gib": round(lmax_gib, 4),
            "avg_phys_footprint_gib": round(avg / GIB, 4),
            "peak_resident_gib": round(peak_res / GIB, 4),
            "diskio_read_gib": round(disk_read / GIB, 4),
            "swap_start_mb": round(self.start_swap / MIB, 2),
            "swap_end_mb": round(self.end_swap / MIB, 2),
            "swap_delta_mb": round(swap_delta_bytes / MIB, 2),
            "limit_gib": self.limit_gib,
            "passed_12gb_cap": (peak_gib <= self.limit_gib and swap_delta_bytes == 0),
            "passed_lifetime_max_cap": (lmax_gib <= self.limit_gib and swap_delta_bytes == 0),
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--limit-gib", type=float, default=12.0)
    ap.add_argument("--interval", type=float, default=0.2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary-out", type=Path, default=None)
    args = ap.parse_args()

    stop = False

    def _handle(_sig, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    wd = Watchdog(args.pid, limit_gib=args.limit_gib, interval=args.interval)

    with args.out.open("w", encoding="utf-8") as f:
        while not stop:
            s = wd.record()
            if s is None:
                break
            f.write(json.dumps(s) + "\n")
            f.flush()
            time.sleep(args.interval)

    summary = wd.finalize()
    summary_path = args.summary_out or args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed_12gb_cap"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
