"""Semua angka dan grafik paper berasal dari CSV mentah melalui skrip ini.

Data asli : python results/plot_results.py
Uji dummy : python results/plot_results.py results/dummy
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
BENCH = ("cpu_benchmark_raw.csv", "gpu_benchmark_raw.csv")
COLD = ("cpu_coldstart_raw.csv", "gpu_coldstart_raw.csv")
KOLOM = ("timestamp,machine,os,python_ver,op,method,N,M_template,p_threads,run_id,"
         "is_warmup,t_total_s,t_h2d_s,t_kernel_s,t_d2h_s,peak_ram_mb,gpu_mem_mb,"
         "rel_err,note").split(",")


def baca(folder, nama_file):
    frames = []
    for nama in nama_file:
        path = folder / nama
        if not path.exists():
            if nama.startswith("gpu"):
                print(f"PERINGATAN: {nama} belum ada, hasil hanya sementara (CPU saja).")
                continue
            sys.exit(f"File belum ada: {path}")
        d = pd.read_csv(path)
        kurang = [c for c in KOLOM if c not in d.columns]
        if kurang:
            sys.exit(f"{nama}: kolom kurang {kurang}")
        d["sumber"] = nama[:3]  # "cpu" atau "gpu"
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["op"] = df.op.str.strip().str.lower()
    df = df[df.op != "noop"].copy()  # uji launch kernel kosong, bukan fft/corr
    asing = sorted(set(df.op) - {"fft", "corr"})
    if asing:
        sys.exit(f"Nilai op harus 'fft' atau 'corr', ditemukan: {asing}")
    # seq = method berawalan "seq"; gpu = berasal dari file gpu_*; sisanya CPU paralel
    df["impl"] = np.where(df.sumber == "gpu", "gpu", np.where(
        df.method.str.lower().str.startswith("seq"), "seq", "cpu"))
    return df.rename(columns={"p_threads": "p"})


def ringkas(df):
    """Statistik per (op, impl, method, N, p), tanpa run warm-up."""
    g = df[df.is_warmup == 0].groupby(["op", "impl", "method", "machine", "N", "p"])
    r = g.t_total_s.agg(n_run="count", median="median", mean="mean", std="std")
    for c in ("t_h2d_s", "t_kernel_s", "t_d2h_s"):
        r[c] = g[c].median()
    r["ram_mb"] = g.peak_ram_mb.max()
    r["vram_mb"] = g.gpu_mem_mb.max()
    r["rel_err_maks"] = g.rel_err.max()
    r = r.reset_index()
    r["throughput_MSps"] = r.N / r["median"] / 1e6
    return r


def scaling(r):
    hasil = []
    for (op, N), g in r.groupby(["op", "N"]):
        t_seq = g.loc[g.impl == "seq", "median"].min()  # baseline sekuensial terbaik
        cpu = g[g.impl == "cpu"].sort_values(["method", "p"])
        satu = cpu[cpu.p == 1].set_index("method")["median"]
        for _, x in cpu.iterrows():
            if x.method not in satu.index:
                sys.exit(f"{x.method} ({op}, N={N}) tidak punya run p=1")
            t_p1 = satu[x.method]
            p, s_abs, s_rel = x.p, t_seq / x["median"], t_p1 / x["median"]
            e = (1 / s_rel - 1 / p) / (1 - 1 / p) if p > 1 else np.nan
            hasil.append(dict(op=op, method=x.method, N=N, p=p, S_abs=s_abs, S_rel=s_rel,
                              E_abs=s_abs / p, E_rel=s_rel / p, karp_flatt=e))
    return pd.DataFrame(hasil)


def kurva(r, op):
    """Median waktu per N untuk empat garis pada Fig 1 / Fig 2."""
    d = r[r.op == op]
    gpu = d[d.impl == "gpu"].set_index("N")
    return pd.DataFrame({
        "Sequential": d[d.impl == "seq"].groupby("N")["median"].min(),
        "CPU paralel terbaik": d[d.impl == "cpu"].groupby("N")["median"].min(),
        "GPU + transfer": gpu["median"],
        "GPU tanpa transfer": gpu["t_kernel_s"],
    }).sort_index()


def break_even(k):
    """N saat GPU+transfer mulai dan tetap lebih cepat dari CPU terbaik."""
    n = k.index.to_numpy(float)
    d = np.log(k["GPU + transfer"] / k["CPU paralel terbaik"]).to_numpy()
    if d[-1] >= 0:
        return None, "GPU tidak pernah menang pada rentang N ini"
    kalah = np.where(d >= 0)[0]
    if len(kalah) == 0:
        return None, "GPU sudah menang sejak N terkecil"
    i = kalah[-1]
    frac = d[i] / (d[i] - d[i + 1])
    nbe = float(np.exp(np.log(n[i]) + frac * (np.log(n[i + 1]) - np.log(n[i]))))
    return nbe, "interpolasi log-log antara dua titik ukur"


def simpan(fig, nama, dummy):
    if dummy:
        fig.text(0.5, 0.5, "DATA DUMMY", fontsize=56, color="red", alpha=0.18,
                 ha="center", va="center", rotation=25)
    fig.tight_layout()
    fig.savefig(OUT / nama, dpi=300)
    plt.close(fig)


def fig_waktu(r, op, judul, nama, dummy):
    k = kurva(r, op).dropna(axis=1, how="all")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    gaya = {"Sequential": "o", "CPU paralel terbaik": "s",
            "GPU + transfer": "^", "GPU tanpa transfer": "v"}
    for c in k.columns:
        ax.loglog(k.index, k[c], marker=gaya[c], label=c)
    if "GPU + transfer" in k:
        nbe, ket = break_even(k)
    else:
        nbe, ket = None, "data GPU belum ada"
    if nbe:
        ax.axvline(nbe, color="gray", ls="--", label=f"Break-even N = {nbe:,.0f}")
    ax.set(title=judul, xlabel="N (sampel)", ylabel="Waktu median (s)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    simpan(fig, nama, dummy)
    return dict(op=op, N_break_even=nbe, keterangan=ket)


def fig_scaling(s, dummy):
    """Satu baris per (op, method CPU), pada N terbesar."""
    kunci = sorted(set(zip(s.op, s.method)))
    fig, axs = plt.subplots(len(kunci), 3, figsize=(12, 3.6 * len(kunci)), squeeze=False)
    for baris, (op, method) in zip(axs, kunci):
        d = s[(s.op == op) & (s.method == method)]
        N = d.N.max()
        d = d[d.N == N].sort_values("p")
        p = d.p.to_numpy(float)
        # Amdahl: fraksi serial f dari least squares pada 1/S = f + (1-f)/p
        x, y = 1 - 1 / p, 1 / d.S_rel.to_numpy() - 1 / p
        f = float(x @ y / (x @ x))
        baris[0].plot(p, d.S_rel, "o-", label="S relatif")
        if d.S_abs.notna().any():
            baris[0].plot(p, d.S_abs, "s-", label="S absolut")
        baris[0].plot(p, p, "k--", label="Ideal")
        baris[0].plot(p, 1 / (f + (1 - f) / p), ":", label=f"Amdahl f={f:.3f}")
        baris[1].plot(p, d.E_rel, "o-")
        baris[2].plot(p[p > 1], d.karp_flatt[d.p > 1], "o-")
        for ax, lab in zip(baris, ("S(p)", "E(p) relatif", "Karp-Flatt e")):
            ax.set(title=f"{op.upper()} {method}, N={N:,}", xlabel="p", ylabel=lab, xticks=p)
            ax.grid(alpha=0.3)
        baris[0].legend(fontsize=8)
    simpan(fig, "fig3_cpu_scaling.png", dummy)


def fig_gpu(dingin, r, dummy):
    ops = sorted(r.op.unique())
    fig, axs = plt.subplots(1, len(ops), figsize=(5.5 * len(ops), 4.5), squeeze=False)
    for ax, op in zip(axs[0], ops):
        d = r[(r.op == op) & (r.impl == "gpu")].sort_values("N")
        v = d[["t_h2d_s", "t_kernel_s", "t_d2h_s"]].to_numpy()
        v = v / v.sum(axis=1, keepdims=True) * 100
        cold = dingin[(dingin.op == op) & (dingin.impl == "gpu")].groupby("N").t_total_s.median()
        x = [f"{n:,}\ncold {cold[n] * 1e3:.1f} ms" if n in cold.index else f"{n:,}" for n in d.N]
        dasar = np.zeros(len(d))
        for j, lab in enumerate(("H2D", "Kernel", "D2H")):
            ax.bar(x, v[:, j], bottom=dasar, label=lab)
            dasar += v[:, j]
        ax.set(title=op.upper(), xlabel="N (cold-start = run pertama)", ylabel="Proporsi waktu (%)")
        ax.legend(fontsize=8)
    simpan(fig, "fig4_gpu_breakdown.png", dummy)


def fig_memori(r, dummy):
    ops = sorted(r.op.unique())
    fig, axs = plt.subplots(1, len(ops), figsize=(5.5 * len(ops), 4.5), squeeze=False)
    for ax, op in zip(axs[0], ops):
        d = r[r.op == op]
        t = pd.DataFrame({
            "RAM CPU (puncak)": d[d.impl == "cpu"].groupby("N").ram_mb.max(),
            "VRAM pool GPU": d[d.impl == "gpu"].groupby("N").vram_mb.max(),
        })
        t = t.dropna(axis=1, how="all")
        t.index = [f"{n:,}" for n in t.index]
        t.plot.bar(ax=ax, rot=0)
        ax.set(title=op.upper(), xlabel="N", ylabel="Puncak memori (MB)")
    simpan(fig, "fig5_memory_profile.png", dummy)


def main():
    global OUT
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    tambahan = ("seq_benchmark_raw.csv",) if (folder / "seq_benchmark_raw.csv").exists() else ()
    df, dingin = baca(folder, BENCH + tambahan), baca(folder, COLD)
    tanda = pd.concat([df.note, dingin.note]).eq("DUMMY")
    dummy = bool(tanda.any())
    if dummy and not tanda.all():
        sys.exit("CSV dummy tercampur dengan CSV asli. Pisahkan dulu.")
    OUT = folder
    r = ringkas(df)
    if not (r.impl == "seq").any():
        print("PERINGATAN: tidak ada baris baseline sekuensial (method 'seq...'), "
              "S_abs kosong.")
    s = scaling(r)
    be = [fig_waktu(r, "fft", "FFT", "fig1_fft_loglog.png", dummy),
          fig_waktu(r, "corr", "Korelasi (matched filter)", "fig2_corr_loglog.png", dummy)]
    fig_scaling(s, dummy)
    if (r.impl == "gpu").any():
        fig_gpu(dingin, r, dummy)
    fig_memori(r, dummy)
    awalan = "DUMMY_" if dummy else ""
    cold = dingin.groupby(["op", "impl", "method", "N"]).t_total_s.median().reset_index()
    for nama, tabel in (("ringkasan", r), ("scaling", s), ("coldstart", cold),
                        ("break_even", pd.DataFrame(be))):
        tabel.to_csv(OUT / f"{awalan}tabel_{nama}.csv", index=False)
    buruk = r[r.rel_err_maks >= 1e-4]
    if len(buruk):
        print("PERINGATAN: rel_err >= 1e-4 pada:")
        print(buruk[["op", "method", "N", "p", "rel_err_maks"]].to_string(index=False))
    mesin = sorted(r.machine.unique())
    print(f"Selesai, hasil di {OUT}. Mesin pada data: {mesin}")


if __name__ == "__main__":
    main()
