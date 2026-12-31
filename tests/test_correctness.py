"""Uji kriteria kebenaran Topik A: error relatif ternormalisasi < 1e-4 per ukuran N."""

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
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline_seq import (
    DEFAULT_M_TEMPLATE,
    DEFAULT_STREAM_PATH,
    corr_seq,
    corr_seq_loop,
    fft_seq,
    load_iq_stream,
    rel_error,
)
from src.cpu_parallel import corr_cpu_parallel, fft_cpu_parallel

TOL = 1e-4
SIZES = [10_000, 100_000, 1_000_000, 10_000_000]
THREADS = [1, 2, 4, 8]


@pytest.fixture(scope="module")
def iq_data():
    if not DEFAULT_STREAM_PATH.is_file():
        pytest.skip(f"Data belum tersedia: {DEFAULT_STREAM_PATH}")
    return load_iq_stream(DEFAULT_STREAM_PATH, DEFAULT_M_TEMPLATE)


def test_corr_loop_matches_numpy_baseline(iq_data):
    stream, h = iq_data
    x = np.ascontiguousarray(stream[:10_000], dtype=np.complex64)
    ref_loop = corr_seq_loop(x, h)
    ref_np = corr_seq(x, h)
    err = rel_error(ref_loop, ref_np)
    print(f"\n[CORR loop vs np.correlate] N=10,000 rel_err={err:.3e}")
    assert err < TOL, f"corr_seq berbeda dari loop murni: rel_err={err:.3e}"


@pytest.mark.parametrize("n", SIZES)
def test_fft_cpu_parallel_correctness(iq_data, n):
    stream, _ = iq_data
    x = np.ascontiguousarray(stream[:n], dtype=np.complex64)
    ref = fft_seq(x)
    for p in THREADS:
        out = fft_cpu_parallel(x, workers=p)
        err = rel_error(ref, out)
        print(f"\n[FFT scipy] N={n:>10,} p={p} rel_err={err:.3e}")
        assert out.dtype == np.complex64
        assert err < TOL, f"FFT scipy gagal N={n}, p={p}: rel_err={err:.3e}"


@pytest.mark.parametrize("n", SIZES)
def test_corr_cpu_parallel_correctness(iq_data, n):
    stream, h = iq_data
    x = np.ascontiguousarray(stream[:n], dtype=np.complex64)
    ref = corr_seq(x, h)
    for p in THREADS:
        out = corr_cpu_parallel(x, h, workers=p)
        err = rel_error(ref, out)
        print(f"\n[CORR numba] N={n:>10,} p={p} rel_err={err:.3e}")
        assert out.dtype == np.complex64
        assert err < TOL, f"CORR numba gagal N={n}, p={p}: rel_err={err:.3e}"


def test_gpu_csv_correctness_if_available():
    gpu_csv = ROOT / "results" / "gpu_benchmark_raw.csv"
    if not gpu_csv.is_file():
        pytest.skip("results/gpu_benchmark_raw.csv belum ada (menunggu Orang 3).")
    checked = 0
    with gpu_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if str(row.get("is_warmup", "0")) != "0":
                continue
            err = float(row["rel_err"])
            checked += 1
            assert err < TOL, (
                f"GPU gagal op={row.get('op')} N={row.get('N')} "
                f"run={row.get('run_id')}: rel_err={err:.3e}"
            )
    assert checked > 0, "Tidak ada baris non-warmup di gpu_benchmark_raw.csv"
    print(f"\n[GPU CSV] {checked} baris non-warmup LOLOS (< {TOL:.0e})")
