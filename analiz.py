"""
PCB kusur siniflandirma - ANALIZ (seed'ler uzerinden)

evaluate.py'nin urettigi <dir>/tahminler.csv dosyalarindan:
  analiz/ana_tablo.csv        her model: seed'ler uzerinden ortalama ± sapma + hiz/boyut
  analiz/mcnemar.csv / .png   15 model cifti, kesin McNemar + Holm, her seed icin
  analiz/hatalar_s<seed>.csv  ana klasorde en az bir modelin yanildigi goruntuler
  analiz/hata_galerisi.png    en cok modelin yanildigi 24 goruntu
  analiz/en_zor_8.txt         gradcam.py --files icin

  python analiz.py --dir cikti cikti_s43 cikti_s44 --data veri

Ilk klasor ana klasordur (seed 42): hiz, boyut ve hata galerisi ondan alinir.
"""
import argparse
import csv
import json
import math
import textwrap
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from istatistik import holm, mcnemar_kesin, metrikler, ort_std

KISA = {"MobileNetV1": "V1", "MobileNetV2": "V2", "MobileNetV3-Large": "V3-L",
        "MobileNetV4-Conv-S": "V4-S", "ShuffleNetV2": "Shuffle", "EfficientFormer-L1": "EffF"}


@dataclass
class Tahminler:
    dosyalar: list   # dosya adina gore sirali
    gercek: list     # dosyalar ile ayni sirada
    modeller: dict   # model -> tahmin listesi (dosyalar ile ayni sirada)


def tahminleri_oku(yol):
    gercek, tahmin, sira = {}, {}, []
    with open(yol, newline="") as f:
        for s in csv.DictReader(f):
            gercek[s["dosya"]] = s["gercek"]
            if s["model"] not in tahmin:
                tahmin[s["model"]] = {}
                sira.append(s["model"])
            tahmin[s["model"]][s["dosya"]] = s["tahmin"]
    dosyalar = sorted(gercek)
    for m in sira:
        if set(tahmin[m]) != set(dosyalar):
            raise SystemExit(f"HATA: {yol}: {m} tum goruntuler icin tahmin icermiyor")
    return Tahminler(dosyalar, [gercek[d] for d in dosyalar],
                     {m: [tahmin[m][d] for d in dosyalar] for m in sira})


def filtrele(t, haric):
    """Kaynak PCB goruntusu `haric` listesinde olan kesimleri cikarir (dosya adi '<kaynak>_<i>.png')."""
    if not haric:
        return t
    tut = [i for i, d in enumerate(t.dosyalar) if Path(d).stem.rsplit("_", 1)[0] not in haric]
    return Tahminler([t.dosyalar[i] for i in tut], [t.gercek[i] for i in tut],
                     {m: [p[i] for i in tut] for m, p in t.modeller.items()})


def ana_tablo(seedler, results, bench):
    """seedler: {seed: Tahminler}. results/bench: ana klasorun results.json / benchmark.json (bench None olabilir)."""
    ilk = next(iter(seedler.values()))
    satirlar = []
    for m in ilk.modeller:
        eksik = [s for s, t in seedler.items() if m not in t.modeller]
        if eksik:
            print(f"!!! {m}: seed {eksik} icinde yok; ana tabloya GIRMEDI")
            continue
        olcum = [metrikler(t.gercek, t.modeller[m]) for t in seedler.values()]
        satir = {"model": m, "seed_sayisi": len(olcum)}
        for k in ("accuracy", "precision", "recall", "f1"):
            ort, std = ort_std([o[k] for o in olcum])
            satir[f"{k}_ort"] = round(ort, 2)
            satir[f"{k}_std"] = "" if math.isnan(std) else round(std, 2)
        hiz = (bench or {}).get("modeller", {}).get(m, {})
        satir.update(params_m=results[m]["params_m"], size_mb=results[m]["size_mb_onnx"],
                     ms=hiz.get("ms_median", ""), fps=hiz.get("fps", ""))
        satirlar.append(satir)
    return satirlar


def mcnemar_tablosu(seedler):
    ilk = next(iter(seedler.values()))
    modeller = [m for m in ilk.modeller if all(m in t.modeller for t in seedler.values())]
    ciftler = list(combinations(modeller, 2))
    satirlar = [{"model_a": a, "model_b": b} for a, b in ciftler]
    for seed, t in seedler.items():
        pler = []
        for satir, (a, b) in zip(satirlar, ciftler):
            da = [p == g for p, g in zip(t.modeller[a], t.gercek)]
            db = [p == g for p, g in zip(t.modeller[b], t.gercek)]
            n_b = sum(x and not y for x, y in zip(da, db))
            n_c = sum(y and not x for x, y in zip(da, db))
            p = mcnemar_kesin(n_b, n_c)
            satir.update({f"b_s{seed}": n_b, f"c_s{seed}": n_c, f"p_s{seed}": p})
            pler.append(p)
        for satir, ph in zip(satirlar, holm(pler)):
            satir[f"p_holm_s{seed}"] = ph
    for satir in satirlar:
        satir["anlamli_seed_sayisi"] = sum(satir[f"p_holm_s{s}"] < 0.05 for s in seedler)
    return satirlar


def hatalar(t):
    """En az bir modelin yanildigi goruntuler; yanilan model sayisina gore azalan, sonra dosya adi."""
    out = []
    for i, d in enumerate(t.dosyalar):
        yanilan = sum(p[i] != t.gercek[i] for p in t.modeller.values())
        if yanilan:
            out.append({"dosya": d, "gercek": t.gercek[i], "yanilan_sayisi": yanilan,
                        **{f"{m}_tahmin": p[i] for m, p in t.modeller.items()}})
    out.sort(key=lambda s: (-s["yanilan_sayisi"], s["dosya"]))
    return out


def csv_yaz(yol, satirlar):
    if not satirlar:
        Path(yol).write_text("")
        return
    with open(yol, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)


def markdown_tablo(tablo):
    def h(s, k):
        return f"{s[k + '_ort']:.2f}" + (f" ± {s[k + '_std']:.2f}" if s[k + "_std"] != "" else "")
    print("\n| Model | Acc | Prec | Rec | Macro-F1 | Param (M) | MB | ms | FPS |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s in tablo:
        print(f"| {s['model']} | {h(s, 'accuracy')} | {h(s, 'precision')} | {h(s, 'recall')} | {h(s, 'f1')} "
              f"| {s['params_m']} | {s['size_mb']} | {s['ms']} | {s['fps']} |")


def mcnemar_isi_haritasi(satirlar, seed, yol):
    modeller = list(dict.fromkeys([s["model_a"] for s in satirlar] + [s["model_b"] for s in satirlar]))
    idx = {m: i for i, m in enumerate(modeller)}
    n = len(modeller)
    M = [[float("nan")] * n for _ in range(n)]
    for s in satirlar:
        i, j = idx[s["model_a"]], idx[s["model_b"]]
        M[i][j] = M[j][i] = s[f"p_holm_s{seed}"]
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(M, cmap="YlOrRd_r", vmin=0, vmax=0.1)
    etiket = [KISA.get(m, m) for m in modeller]
    ax.set_xticks(range(n), etiket, rotation=40, ha="right")
    ax.set_yticks(range(n), etiket)
    for i in range(n):
        for j in range(n):
            if i == j:
                ax.text(j, i, "-", ha="center", va="center", fontsize=9)
            else:
                p = M[i][j]
                ax.text(j, i, f"{p:.3f}" + ("*" if p < 0.05 else ""), ha="center", va="center", fontsize=8)
    ax.set_title(f"McNemar (Holm duzeltmeli p), seed {seed}\n* : p < 0,05")
    fig.colorbar(im, fraction=0.046, label="p (0,1 ve ustu ayni renk)")
    fig.tight_layout()
    fig.savefig(yol, dpi=160)
    plt.close(fig)


def hata_galerisi(hata_satirlari, veri, yol, n=24, sutun=6):
    sec = hata_satirlari[:n]
    if not sec:
        print("Hata yok; galeri uretilmedi")
        return
    modeller = [k[:-len("_tahmin")] for k in sec[0] if k.endswith("_tahmin")]
    satir = math.ceil(len(sec) / sutun)
    fig, axes = plt.subplots(satir, sutun, figsize=(2.5 * sutun, 3.3 * satir), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, h in zip(axes.ravel(), sec):
        ax.imshow(Image.open(Path(veri) / h["dosya"]).convert("RGB"))
        ax.set_title(f"gercek: {h['gercek']}  ({h['yanilan_sayisi']}/{len(modeller)})", fontsize=8)
        yanlis = ", ".join(f"{KISA.get(m, m)}:{h[m + '_tahmin']}" for m in modeller
                           if h[m + "_tahmin"] != h["gercek"])
        ax.text(0.5, -0.03, textwrap.fill(yanlis, 34), transform=ax.transAxes,
                ha="center", va="top", fontsize=6.5, color="firebrick")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", nargs="+", default=["cikti", "cikti_s43", "cikti_s44"])
    ap.add_argument("--data", default="veri")
    ap.add_argument("--out", default="analiz")
    ap.add_argument("--haric", nargs="*", default=[],
                    help="duyarlilik analizi: bu kaynak PCB goruntuleri haric ek tablo (ör. 44000020)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    seedler = {}
    for d in map(Path, args.dir):
        seed = json.loads((d / "kosullar.json").read_text())["seed"]
        if seed in seedler:
            raise SystemExit(f"HATA: seed {seed} iki kez verildi ({d})")
        seedler[seed] = tahminleri_oku(d / "tahminler.csv")
    ilk_seed, ilk = next(iter(seedler.items()))
    for s, t in seedler.items():
        if t.dosyalar != ilk.dosyalar:
            raise SystemExit(f"HATA: seed {s} farkli test goruntuleri iceriyor")

    ana = Path(args.dir[0])
    results = json.loads((ana / "results.json").read_text())
    bench_yol = ana / "benchmark.json"
    bench = json.loads(bench_yol.read_text()) if bench_yol.exists() else None
    if bench is None:
        print("UYARI: benchmark.json yok; hiz sutunlari bos")

    tablo = ana_tablo(seedler, results, bench)
    csv_yaz(out / "ana_tablo.csv", tablo)
    print(f"Seed'ler: {list(seedler)}")
    markdown_tablo(tablo)

    mc = mcnemar_tablosu(seedler)
    csv_yaz(out / "mcnemar.csv", mc)
    mcnemar_isi_haritasi(mc, ilk_seed, out / "mcnemar.png")
    print(f"\nMcNemar: {len(mc)} cift; Holm sonrasi p<0,05:")
    for k in range(len(seedler), -1, -1):
        ciftler = [f"{KISA.get(s['model_a'], s['model_a'])}-{KISA.get(s['model_b'], s['model_b'])}"
                   for s in mc if s["anlamli_seed_sayisi"] == k]
        print(f"  {k}/{len(seedler)} seed'de anlamli: {len(ciftler)} cift {ciftler if ciftler and k else ''}")

    hs = hatalar(ilk)
    csv_yaz(out / f"hatalar_s{ilk_seed}.csv", hs)
    hata_galerisi(hs, args.data, out / "hata_galerisi.png")
    (out / "en_zor_8.txt").write_text("".join(f"{Path(args.data) / h['dosya']}\n" for h in hs[:8]))
    hepsi = [h["dosya"] for h in hs if h["yanilan_sayisi"] == len(ilk.modeller)]
    print(f"\nSeed {ilk_seed}: {len(hs)} goruntude en az bir model yanildi; "
          f"{len(hepsi)} goruntude {len(ilk.modeller)} modelin hepsi yanildi (olasi etiket hatasi adayi):")
    for d in hepsi:
        print("  ", d)

    if args.haric:
        fs = {s: filtrele(t, args.haric) for s, t in seedler.items()}
        n_cikan = len(ilk.dosyalar) - len(fs[ilk_seed].dosyalar)
        print(f"\n===== DUYARLILIK: {args.haric} haric ({n_cikan} kesim cikarildi, "
              f"{len(fs[ilk_seed].dosyalar)} kaldi) =====")
        if n_cikan == 0:
            raise SystemExit(f"HATA: {args.haric} hicbir test kesimiyle eslesmedi")
        tablo_h = ana_tablo(fs, results, bench)
        csv_yaz(out / "ana_tablo_haric.csv", tablo_h)
        markdown_tablo(tablo_h)
        mc_h = mcnemar_tablosu(fs)
        csv_yaz(out / "mcnemar_haric.csv", mc_h)
        print("McNemar (haric):", {k: sum(s["anlamli_seed_sayisi"] == k for s in mc_h)
                                   for k in range(len(fs), -1, -1)}, "(anlamli seed sayisi: cift sayisi)")
    print(f"\nCiktilar: {out}/")


if __name__ == "__main__":
    main()
