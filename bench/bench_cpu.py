import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil

# Tambahkan root repo ke sys.path agar import src.* selalu berjalan
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cpu_parallel import corr_cpu_parallel, fft_cpu_parallel

CSV_COLUMNS = [
    "timestamp",
    "machine",
    "os",
    "python_ver",
    "op",
    "method",
    "N",
    "M_template",
    "p_threads",
    "run_id",
    "is_warmup",
    "t_total_s",
    "t_h2d_s",
    "t_kernel_s",
    "t_d2h_s",
    "peak_ram_mb",
    "gpu_mem_mb",
    "rel_err",
    "note",
]


def rel_error(ref: np.ndarray, out: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref))
    if denom == 0.0:
        return float(np.linalg.norm(ref - out))
    return float(np.linalg.norm(ref - out) / denom)


def get_rss_mb(proc: psutil.Process) -> float:
    return proc.memory_info().rss / (1024**2)


def make_row(
    op: str,
    method: str,
    n: int,
    m_template: int,
    p_threads: int,
    run_id: int,
    is_warmup: int,
    t_total_s: float,
    peak_ram_mb: float,
    err: float,
    note: str = "",
) -> dict:
    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": platform.node(),
        "os": platform.platform(),
        "python_ver": platform.python_version(),
        "op": op,
        "method": method,
        "N": n,
        "M_template": m_template if op == "corr" else 0,
        "p_threads": p_threads,
        "run_id": run_id,
        "is_warmup": is_warmup,
        "t_total_s": f"{t_total_s:.8f}",
        "t_h2d_s": 0.0,
        "t_kernel_s": 0.0,
        "t_d2h_s": 0.0,
        "peak_ram_mb": f"{peak_ram_mb:.2f}",
        "gpu_mem_mb": 0.0,
        "rel_err": f"{err:.6e}",
        "note": note,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def load_signal(data_path: Path | None, max_n: int, m_template: int, dummy: bool):
    if dummy:
        rng = np.random.default_rng(2026)
        stream = (
            rng.standard_normal(max_n) + 1j * rng.standard_normal(max_n)
        ).astype(np.complex64)
        h = (
            rng.standard_normal(m_template) + 1j * rng.standard_normal(m_template)
        ).astype(np.complex64)
        return stream, h, "dummy_signal"

    if data_path is None or not data_path.is_file():
        sys.exit(
            f"[GAGAL] File data tidak ditemukan: {data_path}. "
            "Gunakan --dummy untuk uji coba awal."
        )
    stream = np.load(data_path).astype(np.complex64, copy=False)
    h = np.ascontiguousarray(stream[:m_template], dtype=np.complex64)
    return stream, h, "verified_stream"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU Paralel Topik A")
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "verified" / "topik_a" / "iq_stream_10M_complex64.npy",
        help="Path ke iq_stream_10M_complex64.npy",
    )
    parser.add_argument("--dummy", action="store_true", help="Pakai sinyal acak untuk uji draf")
    parser.add_argument("--sizes", type=str, default="10000,100000,1000000,10000000")
    parser.add_argument("--threads", type=str, default="1,2,4,8")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--m-template", type=int, default=128)
    parser.add_argument("--note", type=str, default="")
    args = parser.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    threads = [int(p) for p in args.threads.split(",")]
    m_template = args.m_template
    proc = psutil.Process()

    stream, h, source_note = load_signal(args.data, max(sizes), m_template, args.dummy)
    base_note = f"{source_note}; {args.note}".strip("; ")

    cold_rows: list[dict] = []
    bench_rows: list[dict] = []

    # --- 1) Cold-start / Warm-up (dipisah ke cpu_coldstart_raw.csv) ---
    x_warm = np.ascontiguousarray(stream[: sizes[0]], dtype=np.complex64)
    ref_fft_w = np.fft.fft(x_warm).astype(np.complex64)
    ref_corr_w = np.correlate(x_warm, h, mode="valid").astype(np.complex64)

    t0 = time.perf_counter()
    out_fft_w = fft_cpu_parallel(x_warm, workers=1)
    t_fft_w = time.perf_counter() - t0
    cold_rows.append(
        make_row("fft", "scipy_fft", sizes[0], m_template, 1, 0, 1, t_fft_w,
                 get_rss_mb(proc), rel_error(ref_fft_w, out_fft_w), f"warmup; {base_note}")
    )

    t0 = time.perf_counter()
    out_corr_w = corr_cpu_parallel(x_warm, h, workers=1)
    t_corr_w = time.perf_counter() - t0
    cold_rows.append(
        make_row("corr", "numba_corr", sizes[0], m_template, 1, 0, 1, t_corr_w,
                 get_rss_mb(proc), rel_error(ref_corr_w, out_corr_w), f"jit_coldstart; {base_note}")
    )

    # --- 2) Benchmark inti (>= 5 run per skenario) ---
    for n in sizes:
        x = np.ascontiguousarray(stream[:n], dtype=np.complex64)
        print(f"\n[N = {n:,}]")

        # Referensi untuk uji rel_err (dihitung sekali di luar pengukuran waktu paralel)
        ref_fft = np.fft.fft(x).astype(np.complex64)
        ref_corr = np.correlate(x, h, mode="valid").astype(np.complex64)

        for p in threads:
            # FFT paralel (scipy.fft)
            for r in range(1, args.runs + 1):
                t0 = time.perf_counter()
                out = fft_cpu_parallel(x, workers=p)
                dt = time.perf_counter() - t0
                err = rel_error(ref_fft, out)
                bench_rows.append(
                    make_row("fft", "scipy_fft", n, m_template, p, r, 0, dt,
                             get_rss_mb(proc), err, base_note)
                )
            print(f"  FFT  p={p}: selesai ({args.runs} run)")

            # Korelasi paralel (Numba prange)
            for r in range(1, args.runs + 1):
                t0 = time.perf_counter()
                out = corr_cpu_parallel(x, h, workers=p)
                dt = time.perf_counter() - t0
                err = rel_error(ref_corr, out)
                bench_rows.append(
                    make_row("corr", "numba_corr", n, m_template, p, r, 0, dt,
                             get_rss_mb(proc), err, base_note)
                )
            print(f"  CORR p={p}: selesai ({args.runs} run)")

    cold_path = ROOT / "results" / "cpu_coldstart_raw.csv"
    bench_path = ROOT / "results" / "cpu_benchmark_raw.csv"
    write_csv(cold_path, cold_rows)
    write_csv(bench_path, bench_rows)
    print(f"\n[OK] Cold-start disimpan ke: {cold_path}")
    print(f"[OK] Benchmark disimpan ke : {bench_path}")


if __name__ == "__main__":
    main()
