"""Final on rapor icin sekilleri ve Turkce bicimlenmis sayilari (sayilar.json) uretir.

Calistirma (proje kokunden):
    .venv/bin/python -m rapor.sekiller
Kesin hiz olcumunden sonra: analiz.py -> rapor.sekiller -> typst compile.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

from analiz import tahminleri_oku

DEMO_DOSYA = "veri/test/short/12100157_01.png"  # alti model de 'copper' diyor (olasi etiket hatasi)
HARIC = ("44000020",)


def tr_sayi(x, d=2):
    """98.8 -> '98,80' (d ondalik basamak, Turkce virgul)."""
    return f"{float(x):.{d}f}".replace(".", ",")


def ort_std(ort, std, d=2):
    return f"{tr_sayi(ort, d)} ± {tr_sayi(std, d)}"


def csv_oku(yol):
    with open(yol, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def toplam_karisiklik(t, siniflar):
    """Tum modellerin tahminlerinin toplandigi karisiklik matrisi (satir: gercek, sutun: tahmin)."""
    idx = {s: i for i, s in enumerate(siniflar)}
    m = np.zeros((len(siniflar), len(siniflar)), dtype=int)
    for tahmin in t.modeller.values():
        for g, p in zip(t.gercek, tahmin):
            m[idx[g], idx[p]] += 1
    return m


def sinif_recall(seedler, siniflar):
    """{model: {sinif: recall (%)}}; her seed ayri hesaplanip ortalamasi alinir."""
    sonuc = {}
    for model in seedler[0].modeller:
        sonuc[model] = {}
        for s in siniflar:
            degerler = []
            for t in seedler:
                ids = [i for i, g in enumerate(t.gercek) if g == s]
                dogru = sum(t.modeller[model][i] == s for i in ids)
                degerler.append(100.0 * dogru / len(ids))
            sonuc[model][s] = float(np.mean(degerler))
    return sonuc


def anlamli_ciftler(satirlar, esik=0.05):
    """{seed: [(model_a, model_b, p_holm)]}: Holm duzeltmeli p < esik olan ciftler."""
    if not satirlar:
        return {}
    seedler = sorted(k.split("_")[-1] for k in satirlar[0] if k.startswith("p_holm_"))
    return {s: [(r["model_a"], r["model_b"], float(r[f"p_holm_{s}"]))
                for r in satirlar if float(r[f"p_holm_{s}"]) < esik] for s in seedler}


def kume_sayilari(veri, siniflar):
    """Her kume icin sinif basina kesim sayisi, toplam ve kaynak goruntu sayisi."""
    sonuc = {}
    for kume in ("train", "val", "test"):
        dosyalar = {s: list((Path(veri) / kume / s).glob("*.png")) for s in siniflar}
        d = {s: len(dosyalar[s]) for s in siniflar}
        d["toplam"] = sum(d[s] for s in siniflar)
        d["goruntu"] = len({p.stem.rsplit("_", 1)[0] for s in siniflar for p in dosyalar[s]})
        sonuc[kume] = d
    return sonuc


def _mcnemar_bicim(satirlar):
    return {s: [[a, b, tr_sayi(p, 3)] for a, b, p in c] for s, c in anlamli_ciftler(satirlar).items()}


def sayilar_uret(ana, haric, mc, mc_haric, bench, kosullar, recall, kume, siniflar):
    """Typst'in okudugu sayilar.json icerigi; tum sayilar Turkce bicimli metin."""
    hiz = {r["model"]: float(r["ms"]) for r in ana}
    par = {r["model"]: float(r["params_m"]) for r in ana}
    en_hizli = min(hiz, key=hiz.get)
    en_dogru = max(ana, key=lambda r: float(r["accuracy_ort"]))["model"]
    return {
        "ana": [{"model": r["model"],
                 "acc": ort_std(r["accuracy_ort"], r["accuracy_std"]),
                 "precision": ort_std(r["precision_ort"], r["precision_std"]),
                 "recall": ort_std(r["recall_ort"], r["recall_std"]),
                 "f1": ort_std(r["f1_ort"], r["f1_std"]),
                 "params": tr_sayi(r["params_m"]),
                 "boyut": tr_sayi(r["size_mb"], 1),
                 "ms": tr_sayi(r["ms"], 1),
                 "fps": tr_sayi(r["fps"], 0)} for r in ana],
        "haric": [{"model": r["model"], "acc": ort_std(r["accuracy_ort"], r["accuracy_std"]),
                   "f1": ort_std(r["f1_ort"], r["f1_std"])} for r in haric],
        "recall_sinif": {m: {s: tr_sayi(v, 1) for s, v in d.items()} for m, d in recall.items()},
        "siniflar": list(siniflar),
        "kume": kume,
        "mcnemar": _mcnemar_bicim(mc),
        "mcnemar_haric": _mcnemar_bicim(mc_haric),
        "ozet": {"en_hizli": en_hizli, "en_dogru": en_dogru,
                 "hiz_kat": tr_sayi(hiz[en_dogru] / hiz[en_hizli], 1),
                 "param_kat": tr_sayi(par[en_dogru] / par[en_hizli], 1)},
        "cihaz": bench["cihaz"], "onnxruntime": bench["onnxruntime"],
        "threads": bench["threads"], "runs": bench["runs"],
        "kosullar": {k: kosullar[k] for k in ("epochs", "batch", "lr", "seed")},
    }
