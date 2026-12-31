"""Baseline sekuensial murni (1 thread) untuk Topik A: Sinyal RF I/Q."""

import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STREAM_PATH = ROOT / "data" / "verified" / "topik_a" / "iq_stream_10M_complex64.npy"
DEFAULT_FRAMES_PATH = ROOT / "data" / "verified" / "topik_a" / "frames_sintetis_N2x128.npz"
DEFAULT_M_TEMPLATE = 128


def load_iq_stream(path: Path = DEFAULT_STREAM_PATH, m_template: int = DEFAULT_M_TEMPLATE):
    """Memuat aliran I/Q complex64 dan template korelasi h = stream[:M]."""
    if not path.is_file():
        raise FileNotFoundError(
            f"File data tidak ditemukan: {path}. Jalankan verify/freeze Topik A terlebih dahulu."
        )
    stream = np.load(path).astype(np.complex64, copy=False)
    h = np.ascontiguousarray(stream[:m_template], dtype=np.complex64)
    return stream, h


def rel_error(ref: np.ndarray, out: np.ndarray) -> float:
    """Error relatif ternormalisasi ||ref - out||_2 / ||ref||_2 dalam presisi complex128."""
    ref64 = np.asarray(ref, dtype=np.complex128)
    out64 = np.asarray(out, dtype=np.complex128)
    denom = float(np.linalg.norm(ref64))
    if denom == 0.0:
        return float(np.linalg.norm(ref64 - out64))
    return float(np.linalg.norm(ref64 - out64) / denom)


def fft_seq(x: np.ndarray) -> np.ndarray:
    """FFT sekuensial 1-thread menggunakan numpy.fft.fft (complex64)."""
    x_c64 = np.ascontiguousarray(x, dtype=np.complex64)
    with threadpool_limits(limits=1):
        return np.asarray(np.fft.fft(x_c64), dtype=np.complex64)


def corr_seq_loop(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Korelasi / matched filter loop Python murni 1-thread (referensi untuk N kecil)."""
    x_c64 = np.ascontiguousarray(x, dtype=np.complex64)
    h_conj = np.ascontiguousarray(np.conj(h), dtype=np.complex64)
    n, m = x_c64.shape[0], h_conj.shape[0]
    out_len = n - m + 1
    out = np.empty(out_len, dtype=np.complex64)
    for i in range(out_len):
        acc = np.complex64(0.0 + 0.0j)
        for j in range(m):
            acc += x_c64[i + j] * h_conj[j]
        out[i] = acc
    return out


def corr_seq(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Korelasi / matched filter sekuensial 1-thread menggunakan numpy.correlate (mode='valid').

    Rumus: out[i] = sum_{j=0}^{M-1} x[i+j] * conj(h[j]).
    """
    x_c64 = np.ascontiguousarray(x, dtype=np.complex64)
    h_c64 = np.ascontiguousarray(h, dtype=np.complex64)
    with threadpool_limits(limits=1):
        return np.asarray(np.correlate(x_c64, h_c64, mode="valid"), dtype=np.complex64)
