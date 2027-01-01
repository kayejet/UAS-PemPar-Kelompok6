import csv
import os
import platform
from datetime import datetime, timezone
import psutil
import numpy as np
import cupy as cp

# 1. Empty kernel untuk mengukur latensi minimum kernel launch
NOOP_KERNEL = cp.RawKernel(r'''
extern "C" __global__
void noop() {}
''', 'noop')

# 2. RawKernel korelasi sliding complex64: out[i] = sum(x[i+j] * conj(h[j]))
CORR_KERNEL = cp.RawKernel(r'''
extern "C" __global__
void corr_c64(const float2* x, const float2* h, float2* out, int out_len, int m) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < out_len) {
        float ar = 0.0f, ai = 0.0f;
        for (int j = 0; j < m; ++j) {
            float2 xv = x[i + j];
            float2 hv = h[j];
            ar += xv.x * hv.x + xv.y * hv.y;
            ai += xv.y * hv.x - xv.x * hv.y;
        }
        out[i].x = ar;
        out[i].y = ai;
    }
}
''', 'corr_c64')

CSV_COLUMNS = [
    "timestamp", "machine", "os", "python_ver", "op", "method",
    "N", "M_template", "p_threads", "run_id", "is_warmup",
    "t_total_s", "t_h2d_s", "t_kernel_s", "t_d2h_s",
    "peak_ram_mb", "gpu_mem_mb", "rel_err", "note"
]

def rel_l2_err(ref: np.ndarray, out: np.ndarray) -> float:
    denom = np.linalg.norm(ref)
    return float(np.linalg.norm(ref - out) / (denom if denom > 0 else 1.0))

def cpu_ref_corr(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    return np.correlate(x, h, mode="valid").astype(np.complex64)

def measure_noop_kernel(repeats: int = 100) -> float:
    NOOP_KERNEL((1,), (32,), ())
    cp.cuda.Stream.null.synchronize()

    times_ms = []
    for _ in range(repeats):
        e0, e1 = cp.cuda.Event(), cp.cuda.Event()
        e0.record()
        NOOP_KERNEL((1,), (32,), ())
        e1.record()
        e1.synchronize()
        times_ms.append(cp.cuda.get_elapsed_time(e0, e1))
    return float(np.median(times_ms) / 1000.0)

def bench_gpu_once(x_cpu: np.ndarray, fn_gpu):
    pool = cp.get_default_memory_pool()
    e0, e1, e2, e3 = [cp.cuda.Event() for _ in range(4)]

    e0.record()
    x_gpu = cp.asarray(x_cpu)
    e1.record()

    y_gpu = fn_gpu(x_gpu)
    e2.record()

    y_cpu = cp.asnumpy(y_gpu)
    e3.record()
    e3.synchronize()

    t_h2d = cp.cuda.get_elapsed_time(e0, e1) / 1000.0
    t_kernel = cp.cuda.get_elapsed_time(e1, e2) / 1000.0
    t_d2h = cp.cuda.get_elapsed_time(e2, e3) / 1000.0
    t_total = cp.cuda.get_elapsed_time(e0, e3) / 1000.0
    gpu_mem_mb = pool.used_bytes() / (1024 ** 2)
    peak_ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)

    del x_gpu, y_gpu
    return {
        "t_total_s": t_total,
        "t_h2d_s": t_h2d,
        "t_kernel_s": t_kernel,
        "t_d2h_s": t_d2h,
        "peak_ram_mb": round(peak_ram_mb, 3),
        "gpu_mem_mb": round(gpu_mem_mb, 3),
    }, y_cpu

def run_corr_gpu(x_gpu: cp.ndarray, h_gpu: cp.ndarray, m: int) -> cp.ndarray:
    out_len = x_gpu.shape[0] - m + 1
    out_gpu = cp.empty(out_len, dtype=cp.complex64)
    threads = 256
    blocks = (out_len + threads - 1) // threads
    CORR_KERNEL((blocks,), (threads,), (x_gpu, h_gpu, out_gpu, out_len, m))
    return out_gpu

def append_rows_csv(filepath: str, rows: list[dict]):
    file_exists = os.path.isfile(filepath)
    with open(filepath, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)
