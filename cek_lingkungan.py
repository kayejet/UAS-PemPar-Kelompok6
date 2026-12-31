import hashlib, importlib, json, platform, sys, psutil
PUSTAKA = ["numpy", "scipy", "numba", "pandas", "psutil", "threadpoolctl", "matplotlib", "pytest"]
versi = {}
for n in PUSTAKA:
    try:
        versi[n] = importlib.import_module(n).__version__
    except ImportError:
        versi[n] = None
info = {
    "python": platform.python_version(),
    "gil_aktif": getattr(sys, "_is_gil_enabled", lambda: True)(),
    "pustaka": versi,
}
data = {
    **info,
    "host": platform.node(),
    "os": platform.platform(),
    "cpu": platform.processor() or platform.machine(),
    "core_fisik": psutil.cpu_count(logical=False),
    "core_logis": psutil.cpu_count(logical=True),
    "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
    "sidik_jari": hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16],
}
with open("results/local_env.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
print(json.dumps(data, indent=2))
