import os

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

# Izinkan p=8 di mesin dengan thread logis < 8 (harus diset sebelum import numba).
os.environ.setdefault("NUMBA_NUM_THREADS", "8")

import numba
import numpy as np
from numba import njit, prange
from scipy.fft import fft as scipy_fft


def fft_cpu_parallel(x: np.ndarray, workers: int) -> np.ndarray:
    """FFT paralel CPU menggunakan scipy.fft (Numba tidak mendukung np.fft di @njit)."""
    x_c64 = np.ascontiguousarray(x, dtype=np.complex64)
    return np.asarray(scipy_fft(x_c64, workers=workers), dtype=np.complex64)


@njit(parallel=True)
def _corr_numba_kernel(x: np.ndarray, h_conj: np.ndarray) -> np.ndarray:
    """Sliding correlation: out[i] = sum(x[i+j] * conj(h[j])), j = 0..M-1."""
    n = x.shape[0]
    m = h_conj.shape[0]
    out_len = n - m + 1
    out = np.empty(out_len, dtype=np.complex64)
    for i in prange(out_len):
        acc = np.complex64(0.0 + 0.0j)
        for j in range(m):
            acc += x[i + j] * h_conj[j]
        out[i] = acc
    return out


def corr_cpu_parallel(x: np.ndarray, h: np.ndarray, workers: int) -> np.ndarray:
    """Korelasi / matched filter paralel CPU menggunakan Numba prange."""
    numba.set_num_threads(workers)
    x_c64 = np.ascontiguousarray(x, dtype=np.complex64)
    h_conj = np.ascontiguousarray(np.conj(h), dtype=np.complex64)
    return _corr_numba_kernel(x_c64, h_conj)