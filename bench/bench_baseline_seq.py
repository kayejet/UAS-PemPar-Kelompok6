import os
for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import csv
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline_seq import DEFAULT_M_TEMPLATE, DEFAULT_STREAM_PATH, corr_seq, fft_seq, load_iq_stream

FIELDNAMES = [
    "timestamp", "machine", "os", "python_ver", "op", "method", "N",
    "M_template", "p_threads", "run_id", "is_warmup", "t_total_s",
    "t_h2d_s", "t_kernel_s", "t_d2h_s", "peak_ram_mb", "gpu_mem_mb",
    "rel_err", "note",
]

SIZES = [10_000, 100_000, 1_000_000, 10_000_000]
RUNS = 5
OUT_CSV = ROOT / "results" / "cpu_baseline_raw.csv"

def main():
    stream, h = load_iq_stream(DEFAULT_STREAM_PATH, DEFAULT_M_TEMPLATE)
    proc = psutil.Process()
    machine = socket.gethostname()
    os_str = platform.platform()
    py_ver = platform.python_version()

    rows = []
    for n in SIZES:
        x = np.ascontiguousarray(stream[:n], dtype=np.complex64)

        # Warm-up 1x (tidak masuk CSV utama)
        _ = fft_seq(x)
        _ = corr_seq(x, h)

        for op, method, fn in (
            ("fft", "numpy_seq", lambda arr: fft_seq(arr)),
            ("corr", "corr_seq", lambda arr: corr_seq(arr, h)),
        ):
            for run_id in range(1, RUNS + 1):
                t0 = time.perf_counter()
                _ = fn(x)
                t_total = time.perf_counter() - t0
                ram_mb = proc.memory_info().rss / (1024 ** 2)
                rows.append({
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "machine": machine,
                    "os": os_str,
                    "python_ver": py_ver,
                    "op": op,
                    "method": method,
                    "N": n,
                    "M_template": 0 if op == "fft" else DEFAULT_M_TEMPLATE,
                    "p_threads": 1,
                    "run_id": run_id,
                    "is_warmup": 0,
                    "t_total_s": f"{t_total:.6f}",
                    "t_h2d_s": 0,
                    "t_kernel_s": 0,
                    "t_d2h_s": 0,
                    "peak_ram_mb": f"{ram_mb:.2f}",
                    "gpu_mem_mb": 0,
                    "rel_err": 0.0,
                    "note": "baseline absolut 1-thread (src/baseline_seq.py)",
                })
                print(f"[OK] {method} N={n} run={run_id} t={t_total:.6f}s")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[SELESAI] Disimpan ke: {OUT_CSV} ({len(rows)} baris data)")

if __name__ == "__main__":
    main()
