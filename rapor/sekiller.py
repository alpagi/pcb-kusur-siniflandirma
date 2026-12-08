"""Final on rapor icin sekilleri ve Turkce bicimlenmis sayilari (sayilar.json) uretir.
Demo ekranlari uretildiginde (--demo-yok verilmezse) ekranlarda cizilen sureler demo.json'a yazilir.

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

from analiz import hatalar, tahminleri_oku

DEMO_DOSYA = "veri/test/short/12100157_01.png"  # alti model de 'copper' diyor (olasi etiket hatasi)
HARIC = ("44000020",)
# Hiz olcum kosulu (Sekil 4 ekseni); rapor/final/ortak.typ hiz-notu ile ayni metin olmali.
# Kesin hiz olcumunden sonra ikisi birlikte degistirilir.
HIZ_NOTU = "ön ölçüm: Apple M3, pilde"


def tr_sayi(x, d=2):
    """98.8 -> '98,80' (d ondalik basamak, Turkce virgul)."""
    return f"{float(x):.{d}f}".replace(".", ",")


def binlik(n):
    """2761 -> '2.761' (Turkce binlik ayiraci)."""
    return f"{int(n):,}".replace(",", ".")


def ort_std(ort, std, d=2):
    return f"{tr_sayi(ort, d)} ± {tr_sayi(std, d)}"


def csv_oku(yol):
    with open(yol, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def model_karisiklik(t, siniflar):
    """{model: karisiklik matrisi} (satir: gercek, sutun: tahmin), tahminler.csv sirasiyla."""
    idx = {s: i for i, s in enumerate(siniflar)}
    sonuc = {}
    for model, tahmin in t.modeller.items():
        m = np.zeros((len(siniflar), len(siniflar)), dtype=int)
        for g, p in zip(t.gercek, tahmin):
            m[idx[g], idx[p]] += 1
        sonuc[model] = m
    return sonuc


def toplam_karisiklik(t, siniflar):
    """Tum modellerin tahminlerinin toplandigi karisiklik matrisi (satir: gercek, sutun: tahmin)."""
    return sum(model_karisiklik(t, siniflar).values())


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


def ornek_sec(veri_test, siniflar, n=4, seed=0, haric=HARIC):
    """Her siniftan n kesim; ayni girdiyle hep ayni secim (rapor sekli tekrarlanabilir)."""
    secim = {}
    for s in siniflar:
        dosyalar = sorted(p for p in (Path(veri_test) / s).glob("*.png")
                          if p.stem.rsplit("_", 1)[0] not in haric)
        secim[s] = random.Random(f"{seed}-{s}").sample(dosyalar, n)
    return secim


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def ciz_karisiklik(m, siniflar, yol):
    """Kosegen gri (dogru), renk yalnizca hatalari gosterir."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    hata = m.astype(float)
    np.fill_diagonal(hata, np.nan)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(hata, cmap="Reds", vmin=0)
    for i in range(len(siniflar)):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, color="#d9d9d9"))
        for j in range(len(siniflar)):
            ax.text(j, i, binlik(m[i, j]), ha="center", va="center", fontsize=9,
                    color="black" if i == j or hata[i, j] < np.nanmax(hata) * 0.6 else "white")
    ax.set_xticks(range(len(siniflar)), siniflar, rotation=30)
    ax.set_yticks(range(len(siniflar)), siniflar)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    fig.colorbar(im, ax=ax, label="Hata sayısı (seed 42, 6 modelin toplamı)")
    fig.tight_layout()
    fig.savefig(yol, dpi=200)
    plt.close(fig)


def ciz_model_karisiklik(matrisler, siniflar, yol, sutun=3):
    """Model basina karisiklik matrisleri tek sekilde (2x3); renk olcegi ortak, kosegen gri."""
    plt = _plt()
    from matplotlib.patches import Rectangle
    hata_matrisi = {m: v.astype(float) for m, v in matrisler.items()}
    for h in hata_matrisi.values():
        np.fill_diagonal(h, np.nan)
    ust = max(np.nanmax(h) for h in hata_matrisi.values())
    satir = -(-len(matrisler) // sutun)
    fig, axs = plt.subplots(satir, sutun, figsize=(6.4, 2.0 * satir + 0.3), squeeze=False,
                            layout="constrained")
    n = len(siniflar)
    for k, (ax, (model, m)) in enumerate(zip(axs.ravel(), matrisler.items())):
        h = hata_matrisi[model]
        im = ax.imshow(h, cmap="Reds", vmin=0, vmax=ust)
        for i in range(n):
            ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, color="#d9d9d9"))
            for j in range(n):
                ax.text(j, i, binlik(m[i, j]), ha="center", va="center", fontsize=5.5,
                        color="black" if i == j or h[i, j] < ust * 0.6 else "white")
        ax.set_title(f"{model} ({int(np.nansum(h))} hata)", fontsize=7)
        ax.set_xticks(range(n), siniflar if k // sutun == satir - 1 else [""] * n, rotation=40,
                      ha="right", fontsize=6)
        ax.set_yticks(range(n), siniflar if k % sutun == 0 else [""] * n, fontsize=6)
        ax.tick_params(length=2, pad=1.5)
        if k // sutun == satir - 1:
            ax.set_xlabel("Tahmin", fontsize=6.5)
        if k % sutun == 0:
            ax.set_ylabel("Gerçek", fontsize=6.5)
    for ax in axs.ravel()[len(matrisler):]:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.set_label("Hata sayısı (seed 42)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(yol, dpi=250)
    plt.close(fig)


def galeri_secimi(t, n=24):
    """analiz.hata_galerisi ile ayni secim: en cok modelin yanildigi n kesim (analiz.hatalar sirasi)."""
    return hatalar(t)[:n]


def _yanlis_tahminler(h, modeller):
    """'copper: V1, V2' bicimli satirlar; tum modeller ayni yanlis sinifi dediyse 'hepsi: copper'."""
    grup = {}
    for m in modeller:
        p = h[m + "_tahmin"]
        if p != h["gercek"]:
            grup.setdefault(p, []).append(KISA.get(m, m))
    if len(grup) == 1 and len(next(iter(grup.values()))) == len(modeller):
        return [f"hepsi: {next(iter(grup))}"]
    return [f"{p}: {', '.join(ms)}" for p, ms in grup.items()]


def ciz_hata_galerisi(secim, veri, yol, sutun=6):
    """Turkce hata galerisi: kesim, kesim adi, gercek sinif (yanilan/model sayisi), yanlis tahminler."""
    import textwrap

    from PIL import Image
    if not secim:
        print("Hata yok; galeri uretilmedi")
        return
    plt = _plt()
    modeller = [k[:-len("_tahmin")] for k in secim[0] if k.endswith("_tahmin")]
    satir = -(-len(secim) // sutun)
    fig, axs = plt.subplots(satir, sutun, figsize=(6.4, 1.85 * satir), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, h in zip(axs.ravel(), secim):
        ax.imshow(Image.open(Path(veri) / h["dosya"]).convert("RGB"))
        ax.set_title(f"{Path(h['dosya']).stem}\ngerçek: {h['gercek']} ({h['yanilan_sayisi']}/{len(modeller)})",
                     fontsize=6, linespacing=1.15, pad=2)
        metin = "\n".join(textwrap.fill(s, 24) for s in _yanlis_tahminler(h, modeller))
        ax.text(0.5, -0.03, metin, transform=ax.transAxes, ha="center", va="top", fontsize=5.8,
                color="#c0141c", linespacing=1.1)
    fig.tight_layout(pad=0.2, w_pad=0.9, h_pad=1.6)
    fig.savefig(yol, dpi=250)
    plt.close(fig)


def ciz_ornekler(secim, yol):
    from PIL import Image
    plt = _plt()
    siniflar = list(secim)
    n = len(next(iter(secim.values())))
    fig, axs = plt.subplots(len(siniflar), n, figsize=(1.6 * n, 1.6 * len(siniflar)))
    for i, s in enumerate(siniflar):
        for j, p in enumerate(secim[s]):
            ax = axs[i, j]
            ax.imshow(Image.open(p).convert("L"), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(s, fontsize=10)
    fig.tight_layout()
    fig.savefig(yol, dpi=200)
    plt.close(fig)


def ciz_dogruluk_gecikme(ana, yol):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for r in ana:
        x, y, e = float(r["ms"]), float(r["accuracy_ort"]), float(r["accuracy_std"])
        ax.errorbar(x, y, yerr=e, fmt="o", capsize=3, color="#1f50b4")
        ax.annotate(r["model"], (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel(f"CPU gecikmesi (ms, tek görüntü) — {HIZ_NOTU}")
    ax.set_ylabel("Test doğruluğu (%), 3 seed ort. ± sapma")
    from matplotlib.ticker import FuncFormatter
    virgul = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(virgul)
    ax.yaxis.set_major_formatter(virgul)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(yol, dpi=200)
    plt.close(fig)


# Kategorik renkler (dataviz varsayilan paleti, sabit sira; CVD dogrulamasi gecti). Acik zeminde
# bazilarinin kontrasti 3:1'in altinda oldugu icin her model ayrica kendi isaretcisiyle cizilir.
MODEL_RENK = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MODEL_ISARET = ["o", "s", "^", "D", "v", "P"]
# 6 sinif, etiket yumusatma 0,1: hedef dagilimin entropisi, kaybin alabilecegi en kucuk deger.
YUMUSATMA, SINIF_SAYISI = 0.1, 6


def kayip_tabani(eps=YUMUSATMA, k=SINIF_SAYISI):
    """Etiket yumusatmali capraz entropinin alt siniri (hedef dagilimin entropisi)."""
    dogru, diger = 1 - eps + eps / k, eps / k
    terim = lambda q: q * np.log(q) if q > 0 else 0.0
    return float(-(terim(dogru) + (k - 1) * terim(diger)))


def egitim_gecmisi(sonuclar):
    """results.json listesinden (seed basina bir) model basina epoch ortalamasi ve sapmasi.

    Doner: {model: {"kayip": (ort, std), "val": (ort, std), "en_iyi": [seed basina epoch]}}
    """
    gecmis = {}
    for m in sonuclar[0]:
        kayip = np.array([[h["loss"] for h in r[m]["history"]] for r in sonuclar], dtype=float)
        val = np.array([[h["val_acc"] for h in r[m]["history"]] for r in sonuclar], dtype=float)
        sapma = (lambda a: a.std(0, ddof=1)) if len(sonuclar) > 1 else (lambda a: np.zeros(a.shape[1]))
        gecmis[m] = {"kayip": (kayip.mean(0), sapma(kayip)), "val": (val.mean(0), sapma(val)),
                     "en_iyi": [int(np.argmax(v)) + 1 for v in val]}
    return gecmis


def egitim_ozeti(gecmis):
    """Metinde gecen egitim sayilari, Turkce bicimli."""
    son_kayip = [g["kayip"][0][-1] for g in gecmis.values()]
    son_val = [g["val"][0][-1] for g in gecmis.values()]
    ilk_val = [g["val"][0][0] for g in gecmis.values()]
    en_iyi = [e for g in gecmis.values() for e in g["en_iyi"]]
    return {"epoch": len(next(iter(gecmis.values()))["kayip"][0]),
            "kayip_taban": tr_sayi(kayip_tabani()),
            "son_kayip_min": tr_sayi(min(son_kayip)), "son_kayip_max": tr_sayi(max(son_kayip)),
            "ilk_val_min": tr_sayi(min(ilk_val), 1), "ilk_val_max": tr_sayi(max(ilk_val), 1),
            "son_val_min": tr_sayi(min(son_val)), "son_val_max": tr_sayi(max(son_val)),
            "en_iyi_min": min(en_iyi), "en_iyi_max": max(en_iyi)}


def ciz_egitim_egrileri(gecmis, yol):
    """Solda egitim kaybi, sagda dogrulama dogrulugu (epoch basina, seed ortalamasi ± sapma)."""
    plt = _plt()
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    virgul = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for i, (m, g) in enumerate(gecmis.items()):
        renk, isaret = MODEL_RENK[i % len(MODEL_RENK)], MODEL_ISARET[i % len(MODEL_ISARET)]
        for ax, (ort, std) in ((ax1, g["kayip"]), (ax2, g["val"])):
            x = np.arange(1, len(ort) + 1)
            ax.fill_between(x, ort - std, ort + std, color=renk, alpha=0.15, linewidth=0)
            ax.plot(x, ort, color=renk, linewidth=1.5, marker=isaret, markersize=3.5, label=m)
    ax1.axhline(kayip_tabani(), color="#888888", linewidth=0.8, linestyle="--")
    ax1.annotate(f"alt sınır {tr_sayi(kayip_tabani())}", (len(ort), kayip_tabani()),
                 textcoords="offset points", xytext=(0, 4), ha="right", fontsize=7, color="#555555")
    ax1.set_ylabel("Eğitim kaybı")
    ax2.set_ylabel("Doğrulama doğruluğu (%)")
    ax2.set_ylim(60, 100.5)
    # sagda yakin cekim: son epoch'lar 98-100 araliginda
    ic = ax2.inset_axes([0.42, 0.12, 0.54, 0.5])
    for i, (m, g) in enumerate(gecmis.items()):
        ort, std = g["val"]
        x = np.arange(1, len(ort) + 1)
        ic.plot(x[4:], ort[4:], color=MODEL_RENK[i], linewidth=1.2, marker=MODEL_ISARET[i], markersize=2.5)
    ic.set_ylim(98, 100)
    ic.tick_params(labelsize=6)
    ic.yaxis.set_major_formatter(virgul)
    ic.grid(alpha=0.3)
    ic.set_title("5.–15. epoch (yakın çekim)", fontsize=6.5)
    for ax in (ax1, ax2):
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_formatter(virgul)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(yol, dpi=200)
    plt.close(fig)


KISA = {"MobileNetV1": "V1", "MobileNetV2": "V2", "MobileNetV3-Large": "V3-L",
        "MobileNetV4-Conv-S": "V4-S", "ShuffleNetV2": "ShuffleV2", "EfficientFormer-L1": "EffF-L1"}


def mcnemar_matrisi(satirlar, modeller, seed):
    """Holm duzeltmeli p degerleri; alt ucgen (satir > sutun) dolu, digerleri NaN."""
    idx = {m: i for i, m in enumerate(modeller)}
    p = np.full((len(modeller), len(modeller)), np.nan)
    for r in satirlar:
        i, j = sorted((idx[r["model_a"]], idx[r["model_b"]]), reverse=True)
        p[i, j] = float(r[f"p_holm_{seed}"])
    return p


def ciz_mcnemar(satirlar, yol, esik=0.05):
    """Her seed icin bir panel: alt ucgen model x model, hucrede Holm duzeltmeli p (virgullu)."""
    plt = _plt()
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle
    modeller = list(dict.fromkeys([r["model_a"] for r in satirlar] + [r["model_b"] for r in satirlar]))
    seedler = sorted(k.split("_")[-1] for k in satirlar[0] if k.startswith("p_holm_"))
    n = len(modeller)
    fig, axs = plt.subplots(1, len(seedler), figsize=(6.3, 2.75), sharey=True)
    for ax, s in zip(np.atleast_1d(axs), seedler):
        p = mcnemar_matrisi(satirlar, modeller, s)
        ax.imshow(np.where(np.isnan(p), np.nan, (p < esik).astype(float)),
                  cmap=ListedColormap(["#eef1f6", "#d6604d"]), vmin=0, vmax=1)
        for i in range(n):
            for j in range(n):
                if np.isnan(p[i, j]):
                    continue
                anlamli = p[i, j] < esik
                ax.text(j, i, tr_sayi(p[i, j], 3).replace("1,000", "1"), ha="center", va="center",
                        fontsize=6.5, color="white" if anlamli else "black",
                        fontweight="bold" if anlamli else "normal")
                if anlamli:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.2, ec="#67001f"))
        ax.set_xlim(-0.5, n - 1.5)
        ax.set_ylim(n - 0.5, 0.5)
        ax.set_xticks(range(n - 1), [KISA.get(m, m) for m in modeller[:-1]], rotation=45, ha="right",
                      fontsize=7)
        ax.set_yticks(range(1, n), [KISA.get(m, m) for m in modeller[1:]], fontsize=7)
        ax.set_title(f"seed {s[1:]}", fontsize=8)
        for kenar in ax.spines.values():
            kenar.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(yol, dpi=250)
    plt.close(fig)


def gradcam_ornekleri(veri_test, siniflar, per_class=2, seed=0):
    """gradcam.py ile ayni secim (tek rastgele uretec, siniflar sirayla): [(dosya, gercek sinif)]."""
    rng = random.Random(seed)
    secim = []
    for c in siniflar:
        dosyalar = sorted((Path(veri_test) / c).glob("*.png"))
        secim += [(f, c) for f in rng.sample(dosyalar, min(per_class, len(dosyalar)))]
    return secim


def gradcam_hesapla(cikti, ornekler):
    """Seed 42 PyTorch modelleriyle Grad-CAM; gradcam.py'nin fonksiyonlarini kullanir.
    Doner: [(dosya, gercek, [(model, isi haritasi, tahmin, olasilik), ...])]."""
    import torch
    from PIL import Image

    from gradcam import grad_cam
    from train import IMG, MODELS, build_model, test_transform

    d = Path(cikti)
    siniflar = (d / "classes.txt").read_text().splitlines()
    adlar = [n for n in MODELS if (d / f"{n}.pt").exists()]
    modeller = {}
    for n in adlar:
        m = build_model(n, len(siniflar), pretrained=False)
        m.load_state_dict(torch.load(d / f"{n}.pt", map_location="cpu"))
        modeller[n] = m.eval()
    tf = test_transform()
    sonuc = []
    for yol, gercek in ornekler:
        img = Image.open(yol).convert("RGB").resize((IMG, IMG))
        x = tf(img).unsqueeze(0)
        hucreler = []
        for n in adlar:
            cam, cls, p = grad_cam(modeller[n], n, x)
            hucreler.append((n, cam, siniflar[cls], p))
        sonuc.append((img, gercek, hucreler))
    return sonuc


GRADCAM_AD = {"MobileNetV3-Large": "MobileNetV3-L", "MobileNetV4-Conv-S": "MobileNetV4-S",
              "EfficientFormer-L1": "EffFormer-L1"}


def ciz_gradcam(satirlar, yol):
    """Metin genisliginde (6,3 inc) Grad-CAM izgarasi: yazilar raporda gercek boyutunda (6 pt)."""
    plt = _plt()
    n_sutun = 1 + len(satirlar[0][2])
    fig, axs = plt.subplots(len(satirlar), n_sutun, figsize=(6.3, 0.97 * len(satirlar) + 0.15),
                            squeeze=False)
    for r, (img, gercek, hucreler) in enumerate(satirlar):
        axs[r, 0].imshow(img)
        axs[r, 0].set_title(f"gerçek: {gercek}", fontsize=6, pad=1.5)
        for c, (model, cam, tahmin, p) in enumerate(hucreler, start=1):
            axs[r, c].imshow(img)
            axs[r, c].imshow(cam, cmap="jet", alpha=0.45)
            dogru = tahmin == gercek
            baslik = f"{tahmin} %{p * 100:.0f}"
            if r == 0:
                baslik = f"{GRADCAM_AD.get(model, model)}\n{baslik}"
            axs[r, c].set_title(baslik, fontsize=6, color="#1a7a2e" if dogru else "#c0141c",
                                fontweight="normal" if dogru else "bold", pad=1.5)
    for ax in axs.ravel():
        ax.axis("off")
    # Basliklar kendi satirlarina yakin (pad=1.5), satir arasi genis (h_pad): baslik ustteki satira
    # degil alttaki resme ait gorunsun.
    fig.tight_layout(pad=0.2, h_pad=1.4, w_pad=0.4)
    fig.savefig(yol, dpi=250)
    plt.close(fig)


def demo_sayilari(kart, sonuclar, secili):
    """Kart gorunumlerinde cizilen sayilar (demo.json): kesim sayisi, model basina dogru sayisi,
    kartin tum kesimlerindeki toplam ve kesim basina model suresi (Turkce bicimli)."""
    n = len(kart.kusurlar)
    return {
        "kart": kart.ad, "kesim": n, "secili": secili,
        "modeller": {ad: {"dogru": sum(t == k.gercek for t, k in zip(s.tahminler, kart.kusurlar)),
                          "toplam_ms": tr_sayi(s.ms_toplam, 1),
                          "kesim_ms": tr_sayi(s.ms_toplam / max(n, 1), 1)}
                     for ad, s in sonuclar.items()},
    }


def demo_ekranlari(cikti, pcb, dosya, hedef, threads=4):
    """Canli demonun uc gorunumunu demonun kendi cizim koduyla PNG olarak kaydeder."""
    import time

    import cv2

    import demo

    d = Path(cikti)
    classes = (d / "classes.txt").read_text(encoding="utf-8").splitlines()
    results = json.loads((d / "results.json").read_text())
    models = [demo.Model(n, d / f"{n}.onnx", info, threads)
              for n, info in results.items() if (d / f"{n}.onnx").exists()]
    square = demo.center_square(cv2.imread(str(dosya)))
    x = demo.preprocess(square)
    for m in models:                     # demodaki 'b' tusu gibi: hepsi ayni kesimde olculur
        for _ in range(25):
            m.run(x)
    cur = next(i for i, m in enumerate(models) if m.name == "ShuffleNetV2")
    baglam = demo.KartBaglami(pcb, models, classes)
    kart, kusur = baglam.bul(dosya)
    if kart is None:
        raise SystemExit(f"{dosya} icin kart bulunamadi; DeepPCB/PCBData gerekli")
    true = Path(dosya).parent.name
    t0 = time.perf_counter()
    for _ in range(20):                  # toplam FPS: on isleme + model + cizim
        probs = models[cur].run(demo.preprocess(square))
        demo.draw(square, models, cur, probs, classes, 1.0, true, kart, kusur)
    fps = 20 / (time.perf_counter() - t0)
    ekranlar = {"demo_ana.png": demo.draw(square, models, cur, probs, classes, fps, true, kart, kusur),
                "demo_sablon.png": baglam.ciz("sablon", cur),
                "demo_alti.png": baglam.ciz("alti", cur)}
    yollar = []
    for ad, tuval in ekranlar.items():
        yol = Path(hedef) / ad
        if not cv2.imwrite(str(yol), tuval):
            raise SystemExit(f"HATA: {yol} yazilamadi")
        yollar.append(yol)
    # baglam.sonuc onbellekli: cizilen ekranlarla ayni sureler
    sayilar = demo_sayilari(kart, {m.name: baglam.sonuc(j) for j, m in enumerate(models)}, models[cur].name)
    return yollar, sayilar


def main():
    ap = argparse.ArgumentParser(description="Final on rapor sekilleri ve sayilar.json")
    ap.add_argument("--dirs", nargs="+", default=["cikti", "cikti_s43", "cikti_s44"])
    ap.add_argument("--veri", default="veri")
    ap.add_argument("--pcb", default="DeepPCB/PCBData")
    ap.add_argument("--out", default="rapor/final")
    ap.add_argument("--demo-dosya", default=DEMO_DOSYA)
    ap.add_argument("--demo-yok", action="store_true", help="demo ekranlarini uretme")
    ap.add_argument("--gradcam-yok", action="store_true", help="Grad-CAM sekillerini uretme (PyTorch gerekir)")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "sekiller").mkdir(parents=True, exist_ok=True)
    (out / "veri").mkdir(parents=True, exist_ok=True)
    ilk = Path(a.dirs[0])
    siniflar = (ilk / "classes.txt").read_text(encoding="utf-8").splitlines()
    seedler = [tahminleri_oku(Path(d) / "tahminler.csv") for d in a.dirs]

    ciz_karisiklik(toplam_karisiklik(seedler[0], siniflar), siniflar, out / "sekiller" / "karisiklik_toplam.png")
    ciz_model_karisiklik(model_karisiklik(seedler[0], siniflar), siniflar,
                         out / "sekiller" / "karisiklik_modeller.png")
    ciz_hata_galerisi(galeri_secimi(seedler[0]), a.veri, out / "sekiller" / "hata_galerisi.png")
    ciz_ornekler(ornek_sec(Path(a.veri) / "test", siniflar), out / "sekiller" / "ornek_kesimler.png")
    ana = csv_oku("analiz/ana_tablo.csv")
    ciz_dogruluk_gecikme(ana, out / "sekiller" / "dogruluk_gecikme.png")
    gecmis = egitim_gecmisi([json.loads((Path(d) / "results.json").read_text(encoding="utf-8")) for d in a.dirs])
    ciz_egitim_egrileri(gecmis, out / "sekiller" / "egitim_egrileri.png")

    ciz_mcnemar(csv_oku("analiz/mcnemar.csv"), out / "sekiller" / "mcnemar.png")
    if not a.gradcam_yok:
        dogru = gradcam_hesapla(ilk, gradcam_ornekleri(Path(a.veri) / "test", siniflar))
        for k in range(0, len(dogru), 4):          # 4 satirlik parcalar: metinle ayni sayfaya sigar
            ciz_gradcam(dogru[k:k + 4], out / "sekiller" / f"gradcam_{k // 4 + 1}.png")
        zor = [(Path(s), Path(s).parent.name) for s in
               Path("analiz/en_zor_8.txt").read_text(encoding="utf-8").split()]
        ciz_gradcam(gradcam_hesapla(ilk, zor), out / "sekiller" / "gradcam_hatalar.png")

    sayilar = sayilar_uret(
        ana, csv_oku("analiz/ana_tablo_haric.csv"),
        csv_oku("analiz/mcnemar.csv"), csv_oku("analiz/mcnemar_haric.csv"),
        json.loads((ilk / "benchmark.json").read_text()), json.loads((ilk / "kosullar.json").read_text()),
        sinif_recall(seedler, siniflar), kume_sayilari(a.veri, siniflar), siniflar)
    sayilar["egitim"] = egitim_ozeti(gecmis)
    (out / "veri" / "sayilar.json").write_text(json.dumps(sayilar, ensure_ascii=False, indent=1), encoding="utf-8")
    if not a.demo_yok:                  # demo.json yalnizca ekranlarla birlikte yazilir
        yollar, demo_sayi = demo_ekranlari(ilk, a.pcb, a.demo_dosya, out / "sekiller")
        (out / "veri" / "demo.json").write_text(json.dumps(demo_sayi, ensure_ascii=False, indent=1),
                                                encoding="utf-8")
        for yol in yollar + [out / "veri" / "demo.json"]:
            print("Yazildi:", yol)
    print("Yazildi:", out / "veri" / "sayilar.json")


if __name__ == "__main__":
    main()
