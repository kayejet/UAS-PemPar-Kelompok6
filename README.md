# Proyek Akhir Sistem Paralel — Topik A
**Akselerasi Pemrosesan Sinyal RF Hibrida (CPU Multi-Core vs. GPU CuPy di Google Colab T4)**

## Struktur Repositori
- `src/` — kode sekuensial (`baseline_seq.py`), CPU paralel (`cpu_parallel.py`), dan GPU (`gpu_cupy.py`)
- `tests/` — uji kriteria kebenaran (`rel_err < 1e-4` per `N`)
- `bench/` — harness benchmark & skrip reproduksi 1 perintah (`run_all.py`)
- `results/` — log CSV mentah, info lingkungan (`local_env.json`, `colab_env.json`), `plot_results.py`, dan grafik
- `data/` — `download_verified_datasets.py` & manifest (data mentah tidak di-commit)
- `colab/` — notebook Google Colab T4

## Catatan Pengungkapan AI
*(Lengkapi di akhir proyek: sebutkan alat AI yang digunakan dan pastikan seluruh angka berasal dari log CSV mentah.)*
