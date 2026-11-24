"""
PCB kusur siniflandirma - HIZ OLCUMU (cikarim suresi ve FPS)

Tum modelleri AYNI cihazda, AYNI ayarla (CPU, sabit is parcacigi sayisi,
tek goruntu) olcer. Demo laptopunda calistirin ki tablo ile canli gosterim
ayni cihazi yansitsin.

  pip install onnxruntime numpy
  python benchmark.py --dir cikti

Cikti: ekrana tablo + cikti/benchmark.json + cikti/tablo.csv
(tablo.csv; dogruluk, F1, parametre, boyut, ms ve FPS'i tek tabloda birlestirir)
"""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def cpu_name():
    """Raporda yazilacak islemci adi (platform.processor() Mac'te yalnizca 'arm' verir)."""
    import os
    import subprocess
    try:
        if platform.system() == "Darwin":
            name = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        elif platform.system() == "Linux":
            name = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
        elif platform.system() == "Windows":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                name = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        else:
            name = platform.processor()
    except Exception:
        name = platform.processor() or platform.machine()
    return f"{name}, {os.cpu_count()} cekirdek, {platform.system()}"


def measure(path, threads, runs, warmup):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    x = np.random.default_rng(0).standard_normal((1, 3, 224, 224)).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {name: x})
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, {name: x})
        times.append((time.perf_counter() - t) * 1000)
    times = np.array(times)
    return {"ms_median": round(float(np.median(times)), 2),
            "ms_mean": round(float(times.mean()), 2),
            "ms_std": round(float(times.std()), 2),
            "fps": round(1000 / float(np.median(times)), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="cikti")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()

    d = Path(args.dir)
    results = json.loads((d / "results.json").read_text())
    bench = {"cihaz": cpu_name(), "onnxruntime": ort.__version__, "threads": args.threads,
             "runs": args.runs, "modeller": {}}
    rows = []
    for name, r in results.items():
        path = d / f"{name}.onnx"
        if not path.exists():
            print(f"!!! {name}: .onnx yok, tabloya GIRMEDI (train.py ciktisindaki ONNX hatasina bakin)")
            continue
        if Path(str(path) + ".data").exists():
            print(f"!!! {name}: agirliklar ayri .onnx.data dosyasinda; boyut yanlis olculur. "
                  f"Guncel train.py ile yeniden aktarin.")
        m = measure(path, args.threads, args.runs, args.warmup)
        bench["modeller"][name] = m
        rows.append({"model": name, "accuracy": r.get("accuracy"), "precision": r.get("precision_macro"),
                     "recall": r.get("recall_macro"), "macro_f1": r.get("f1_macro"),
                     "params_m": r.get("params_m"), "size_mb": round(path.stat().st_size / 1e6, 2), **m})

    (d / "benchmark.json").write_text(json.dumps(bench, indent=2))
    if rows:
        with open(d / "tablo.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    print(f"\nCihaz: {bench['cihaz']} | {args.threads} is parcacigi | {args.runs} olcum, tek goruntu")
    print(f"{'Model':20s} {'Acc':>6s} {'F1':>6s} {'Param(M)':>9s} {'MB':>7s} {'ms':>7s} {'FPS':>7s}")
    for r in rows:
        print(f"{r['model']:20s} {r['accuracy'] or 0:6.2f} {r['macro_f1'] or 0:6.2f} {r['params_m'] or 0:9.2f} "
              f"{r['size_mb']:7.2f} {r['ms_median']:7.2f} {r['fps']:7.1f}")


if __name__ == "__main__":
    main()
