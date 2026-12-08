# Final Ön Rapor Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Hocaya teslim edilecek ~15 sayfalık Türkçe final ön raporu Typst ile PDF olarak üretmek; tablolar ve hız değerleri analiz çıktılarından otomatik gelsin.

**Architecture:** `rapor/sekiller.py` analiz çıktılarını (`analiz/*.csv`, `cikti*/tahminler.csv`, `cikti/benchmark.json`, `veri/`) okuyup yeni şekilleri (PNG) ve Türkçe biçimlenmiş sayıları (`rapor/final/veri/sayilar.json`) üretir. Typst kaynakları (`rapor/final/main.typ` + bölüm dosyaları) yalnızca bu JSON'u ve PNG'leri okur; metin elle yazılır. `rapor/kontrol.py` derlenen PDF'teki ana tablo değerlerini CSV'lerle karşılaştırır.

**Tech Stack:** Python 3.12 (`.venv`), numpy, matplotlib 3.11.2, OpenCV + onnxruntime (demo ekranları için mevcut `demo.py`), pypdf, Typst (Homebrew), macOS PDFKit (sayfa görüntüleme, yalnızca bu Mac).

**Spec:** `docs/superpowers/specs/2026-12-08-final-on-rapor-design.md`

## Global Constraints

- Dil: sade, akademik Türkçe. Kullanıcıyla Türkçe konuşulur.
- Kapak: "Altı Hafif Mimarinin PCB Kusur Sınıflandırmasında Aynı Koşullarda Karşılaştırılması" / "Final Ön Rapor" / Grup 4 — Beray Tezcan, Yusuf Görkem Kızılay, Alperen Ağırman / tarih. Ders ve hoca adı yok.
- Kendi sayılarımız Türkçe ondalık virgülle (`98,84 ± 0,08`).
- Hız değerleri her yerde "ön ölçüm (pilde, Apple M3)" diye işaretlenir.
- 44000020 ana tabloda kalır; hariç tutulmuş hali ayrı duyarlılık tablosu.
- Tespit mAP'i ile sınıflandırma doğruluğu birebir karşılaştırılmaz; fark açıkça yazılır.
- Literatür sayıları yalnızca `reports/DeepPCB literatür karşılaştırması.md` ve `research_notes/DeepPCB literatür karşılaştırması/` içindekilerden; işaretler korunur: † yalnızca özet/arama parçası, ‡ hakemsiz, § kaynak kendi içinde tutarsız.
- Abartılı ifade yok; sonuçlar olduğundan iyi gösterilmez. Proje tasarım kararlarına (CLAUDE.md "Tasarım kararları") uyulur.
- Python komutları proje kökünden `.venv/bin/python -m rapor.<modül>` biçiminde çalışır (kökteki `analiz`, `demo` modüllerini içe aktarabilmek için).
- Typst her zaman `--root .` ile proje kökünden derlenir; Typst içindeki yollar köke göre mutlaktır (`/analiz/mcnemar.png`).
- Derleme komutu: `typst compile --root . rapor/final/main.typ rapor/final/PCB_final_on_rapor.pdf`
- Commit mesajları ASCII, Türkçe, şu satırla biter: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Dal: `ek-ozellikler`.

## Dosya haritası

| Dosya | Sorumluluk |
|---|---|
| `rapor/__init__.py` | boş; `rapor` paketini işaretler |
| `rapor/sekiller.py` | sayı biçimleme, recall/karışıklık hesapları, `sayilar.json`, 4 şekil + 3 demo ekranı |
| `rapor/kontrol.py` | PDF metnindeki ana tablo değerlerini CSV ile karşılaştırır |
| `rapor/sayfalar.swift` | PDF sayfalarını PNG'ye çevirir (yalnızca macOS, gözle denetim için) |
| `rapor/final/main.typ` | sayfa ayarı, kapak, özet, içindekiler, bölümleri içe alma, kaynakça, ekler |
| `rapor/final/ortak.typ` | `S` (sayilar.json), tablo yardımcıları, `onolcum` işareti |
| `rapor/final/bolumler/00_ozet.typ` … `10_ekler.typ` | bölüm metinleri |
| `rapor/final/kaynaklar.bib` | kaynakça (BibTeX) |
| `rapor/final/sekiller/*.png`, `rapor/final/veri/sayilar.json` | `sekiller.py` çıktıları (git'e girer) |
| `tests/test_sekiller.py`, `tests/test_kontrol.py` | testler |

---

### Task 1: Sayı biçimleme, hesaplar ve `sayilar.json`

**Files:**
- Create: `rapor/__init__.py`, `rapor/sekiller.py`
- Test: `tests/test_sekiller.py`
- Modify: `requirements.txt` (pypdf satırı)

**Interfaces:**
- Consumes: `analiz.tahminleri_oku(yol) -> Tahminler(dosyalar, gercek, modeller)` (mevcut).
- Produces (sonraki görevler kullanır):
  - `tr_sayi(x, d=2) -> str` — `98.8 -> "98,80"`
  - `ort_std(ort, std, d=2) -> str` — `"98,84 ± 0,08"`
  - `csv_oku(yol) -> list[dict]`
  - `toplam_karisiklik(t: Tahminler, siniflar: list[str]) -> np.ndarray (int, k×k)`
  - `sinif_recall(seedler: list[Tahminler], siniflar) -> {model: {sinif: float %}}`
  - `anlamli_ciftler(satirlar, esik=0.05) -> {"s42": [(a, b, p_holm)], ...}`
  - `kume_sayilari(veri, siniflar) -> {"train"|"val"|"test": {sinif: n, "toplam": n, "goruntu": n}}`
  - `sayilar_uret(ana, haric, mc, mc_haric, bench, kosullar, recall, kume, siniflar) -> dict` (anahtarlar aşağıdaki kodda)

- [ ] **Step 1: Araçları kur**

```bash
brew install typst
typst --version
.venv/bin/python -m pip install pypdf
.venv/bin/python -c "import pypdf; print(pypdf.__version__)"
```
`requirements.txt`'in sonuna `pypdf==<yazdırılan sürüm>` satırını ekle (üstüne `# Rapor denetimi (rapor/kontrol.py)` yorumu).

- [ ] **Step 2: Başarısız testleri yaz** — `tests/test_sekiller.py`

```python
import numpy as np
import pytest

from analiz import Tahminler
from rapor.sekiller import (anlamli_ciftler, kume_sayilari, ort_std, sayilar_uret, sinif_recall,
                            toplam_karisiklik, tr_sayi)

SINIF = ["a", "b"]


def test_tr_sayi():
    assert tr_sayi(98.8) == "98,80"
    assert tr_sayi("0.08") == "0,08"
    assert tr_sayi(219.2, 0) == "219"
    assert tr_sayi(4.56, 1) == "4,6"


def test_ort_std():
    assert ort_std("98.84", "0.08") == "98,84 ± 0,08"


def test_toplam_karisiklik_tum_modelleri_toplar():
    t = Tahminler(["1", "2", "3"], ["a", "b", "b"], {"M1": ["a", "b", "a"], "M2": ["b", "b", "b"]})
    m = toplam_karisiklik(t, SINIF)
    assert m.tolist() == [[1, 1], [1, 3]]
    assert m.sum() == 2 * 3          # model sayisi x goruntu sayisi


def test_sinif_recall_seed_ortalamasi():
    s1 = Tahminler(["1", "2"], ["a", "b"], {"M": ["a", "a"]})   # a:100, b:0
    s2 = Tahminler(["1", "2"], ["a", "b"], {"M": ["a", "b"]})   # a:100, b:100
    r = sinif_recall([s1, s2], SINIF)
    assert r == {"M": {"a": 100.0, "b": 50.0}}


def test_anlamli_ciftler():
    satirlar = [
        {"model_a": "X", "model_b": "Y", "p_holm_s42": "0.5", "p_holm_s44": "0.014"},
        {"model_a": "X", "model_b": "Z", "p_holm_s42": "1.0", "p_holm_s44": "0.2"},
    ]
    assert anlamli_ciftler(satirlar) == {"s42": [], "s44": [("X", "Y", 0.014)]}


def test_kume_sayilari(tmp_path):
    for kume, dosyalar in {"train": ["k1_01", "k1_02", "k2_01"], "val": ["k3_01"], "test": ["k4_01"]}.items():
        for i, ad in enumerate(dosyalar):
            sinif = SINIF[i % 2]
            (tmp_path / kume / sinif).mkdir(parents=True, exist_ok=True)
            (tmp_path / kume / sinif / f"{ad}.png").write_bytes(b"")
    k = kume_sayilari(tmp_path, SINIF)
    assert k["train"] == {"a": 2, "b": 1, "toplam": 3, "goruntu": 2}
    assert k["test"]["goruntu"] == 1


def _ana_satir(model, acc, ms, params):
    return {"model": model, "accuracy_ort": acc, "accuracy_std": "0.1", "precision_ort": acc,
            "precision_std": "0.1", "recall_ort": acc, "recall_std": "0.1", "f1_ort": acc, "f1_std": "0.1",
            "params_m": params, "size_mb": "5.3", "ms": ms, "fps": "625.0"}


def test_sayilar_uret_ozet_ve_bicim():
    ana = [_ana_satir("Hizli", "99.0", "1.6", "1.26"), _ana_satir("Dogru", "99.07", "11.9", "11.40")]
    s = sayilar_uret(ana, ana, [], [], {"cihaz": "Apple M3", "onnxruntime": "1.32.0", "threads": 4, "runs": 200},
                     {"epochs": 15, "batch": 64, "lr": 0.001, "seed": 42},
                     {"Hizli": {"a": 99.04}}, {"test": {}}, SINIF)
    assert s["ana"][0]["acc"] == "99,00 ± 0,10"
    assert s["ana"][0]["ms"] == "1,6"
    assert s["ana"][0]["fps"] == "625"
    assert s["ozet"] == {"en_hizli": "Hizli", "en_dogru": "Dogru", "hiz_kat": "7,4", "param_kat": "9,0"}
    assert s["recall_sinif"]["Hizli"]["a"] == "99,0"
    assert s["mcnemar"] == {} and s["cihaz"] == "Apple M3"
```

- [ ] **Step 3: Testlerin başarısız olduğunu gör**

Run: `.venv/bin/python -m pytest tests/test_sekiller.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'rapor'` ya da `cannot import name`.

- [ ] **Step 4: Uygula** — `rapor/__init__.py` boş dosya; `rapor/sekiller.py`:

```python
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
```

- [ ] **Step 5: Testlerin geçtiğini gör**

Run: `.venv/bin/python -m pytest tests/test_sekiller.py -q`
Expected: 7 passed. Sonra tüm testler: `.venv/bin/python -m pytest -q` → 38 passed (31 + 7).

- [ ] **Step 6: Commit**

```bash
git add rapor/__init__.py rapor/sekiller.py tests/test_sekiller.py requirements.txt
git commit -m "rapor: sayi bicimleme, sinif recall ve sayilar.json (testli)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Şekiller ve `main()` (karışıklık, örnek kesimler, doğruluk–gecikme, sayilar.json)

**Files:**
- Modify: `rapor/sekiller.py` (fonksiyonlar + `main`)
- Test: `tests/test_sekiller.py` (örnek seçimi)
- Create (çıktı): `rapor/final/sekiller/karisiklik_toplam.png`, `ornek_kesimler.png`, `dogruluk_gecikme.png`, `rapor/final/veri/sayilar.json`

**Interfaces:**
- Consumes: Task 1 fonksiyonları.
- Produces: `ornek_sec(veri_test, siniflar, n=4, seed=0, haric=HARIC) -> {sinif: [Path]}`; `ciz_karisiklik(m, siniflar, yol)`; `ciz_ornekler(secim, yol)`; `ciz_dogruluk_gecikme(ana, yol)`; `main()` (Task 3 demo adımını ekler). `sayilar.json` anahtarları Task 1'deki gibi.

- [ ] **Step 1: Başarısız test** — `tests/test_sekiller.py` sonuna:

```python
def test_ornek_sec_sabit_ve_haric(tmp_path):
    from rapor.sekiller import ornek_sec
    for ad in ["11_01", "12_01", "13_01", "14_01", "15_01", "44000020_01"]:
        (tmp_path / "a").mkdir(exist_ok=True)
        (tmp_path / "a" / f"{ad}.png").write_bytes(b"")
    s1 = ornek_sec(tmp_path, ["a"], n=3)
    s2 = ornek_sec(tmp_path, ["a"], n=3)
    assert s1 == s2 and len(s1["a"]) == 3
    assert all("44000020" not in p.name for p in s1["a"])
```

- [ ] **Step 2: Başarısız olduğunu gör**

Run: `.venv/bin/python -m pytest tests/test_sekiller.py::test_ornek_sec_sabit_ve_haric -q`
Expected: FAIL — `cannot import name 'ornek_sec'`.

- [ ] **Step 3: Uygula** — `rapor/sekiller.py`'ye (`sayilar_uret`'ten sonra) ekle:

```python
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
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=9,
                    color="black" if i == j or hata[i, j] < np.nanmax(hata) * 0.6 else "white")
    ax.set_xticks(range(len(siniflar)), siniflar, rotation=30)
    ax.set_yticks(range(len(siniflar)), siniflar)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    fig.colorbar(im, ax=ax, label="Hata sayısı (6 modelin toplamı)")
    fig.tight_layout()
    fig.savefig(yol, dpi=200)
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
    ax.set_xlabel("CPU gecikmesi (ms, tek görüntü) — ön ölçüm: Apple M3, pilde")
    ax.set_ylabel("Test doğruluğu (%), 3 seed ort. ± sapma")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(yol, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Final on rapor sekilleri ve sayilar.json")
    ap.add_argument("--dirs", nargs="+", default=["cikti", "cikti_s43", "cikti_s44"])
    ap.add_argument("--veri", default="veri")
    ap.add_argument("--pcb", default="DeepPCB/PCBData")
    ap.add_argument("--out", default="rapor/final")
    ap.add_argument("--demo-dosya", default=DEMO_DOSYA)
    ap.add_argument("--demo-yok", action="store_true", help="demo ekranlarini uretme")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "sekiller").mkdir(parents=True, exist_ok=True)
    (out / "veri").mkdir(parents=True, exist_ok=True)
    ilk = Path(a.dirs[0])
    siniflar = (ilk / "classes.txt").read_text(encoding="utf-8").splitlines()
    seedler = [tahminleri_oku(Path(d) / "tahminler.csv") for d in a.dirs]

    ciz_karisiklik(toplam_karisiklik(seedler[0], siniflar), siniflar, out / "sekiller" / "karisiklik_toplam.png")
    ciz_ornekler(ornek_sec(Path(a.veri) / "test", siniflar), out / "sekiller" / "ornek_kesimler.png")
    ana = csv_oku("analiz/ana_tablo.csv")
    ciz_dogruluk_gecikme(ana, out / "sekiller" / "dogruluk_gecikme.png")

    sayilar = sayilar_uret(
        ana, csv_oku("analiz/ana_tablo_haric.csv"),
        csv_oku("analiz/mcnemar.csv"), csv_oku("analiz/mcnemar_haric.csv"),
        json.loads((ilk / "benchmark.json").read_text()), json.loads((ilk / "kosullar.json").read_text()),
        sinif_recall(seedler, siniflar), kume_sayilari(a.veri, siniflar), siniflar)
    (out / "veri" / "sayilar.json").write_text(json.dumps(sayilar, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Yazildi:", out / "veri" / "sayilar.json")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Testler ve gerçek çalıştırma**

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m rapor.sekiller --demo-yok
.venv/bin/python -c "import json; s=json.load(open('rapor/final/veri/sayilar.json')); print(s['kume']); print(s['ozet']); print(s['mcnemar'])"
```
Expected: 39 passed. `kume` CLAUDE.md'deki tabloyla birebir: train 5814 kesim / 850 görüntü, val 1059 / 150, test 3140 / 500 ve sınıf sayıları (ör. test copper 464, short 478). `ozet.en_dogru` = EfficientFormer-L1, `en_hizli` = ShuffleNetV2. `mcnemar["s42"]` ve `["s43"]` boş; `["s44"]` iki çift (EffF–V2 ≈ 0,040; EffF–V3-L ≈ 0,014). Fark varsa dur ve nedenini bul.

- [ ] **Step 5: Şekillere bak** — üç PNG'yi Read aracıyla aç. Kontrol: karışıklık matrisinin hücre toplamı 6 × 3.140 = 18.840 (en sık hatalar mousebite↔open, short→pinhole); 6 sınıf × 4 kesim, etiketler doğru; grafikte 6 model adı okunur, eksen etiketinde "ön ölçüm".

- [ ] **Step 6: Commit**

```bash
git add rapor/sekiller.py tests/test_sekiller.py rapor/final/sekiller rapor/final/veri
git commit -m "rapor: karisiklik, ornek kesim ve dogruluk-gecikme sekilleri" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Demo ekranları (ana, şablon, 6 model)

**Files:**
- Modify: `rapor/sekiller.py` (`demo_ekranlari` + `main`'e çağrı)
- Create (çıktı): `rapor/final/sekiller/demo_ana.png`, `demo_sablon.png`, `demo_alti.png`

**Interfaces:**
- Consumes: `demo.Model(name, path, info, threads)` (`.run(x)`, `.ms`, `.name`), `demo.center_square`, `demo.preprocess`, `demo.draw(square, models, cur, probs, classes, fps, true, kart, kusur)`, `demo.KartBaglami(pcb, models, classes)` (`.bul(dosya) -> (kart, kusur)`, `.ciz(gorunum, cur)` ile `"sablon"|"alti"`).
- Produces: `demo_ekranlari(cikti, pcb, dosya, hedef, threads=4) -> list[Path]`.

- [ ] **Step 1: Uygula** — `rapor/sekiller.py`'ye `main`'den önce ekle:

```python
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
        cv2.imwrite(str(yol), tuval)
        yollar.append(yol)
    return yollar
```
`main()` içinde `print("Yazildi: ...")` satırından önce ekle:

```python
    if not a.demo_yok:
        for yol in demo_ekranlari(ilk, a.pcb, a.demo_dosya, out / "sekiller"):
            print("Yazildi:", yol)
```

- [ ] **Step 2: Çalıştır**

Run: `.venv/bin/python -m rapor.sekiller`
Expected: 3 `demo_*.png` yazıldı; hata yok.

- [ ] **Step 3: Ekranlara bak** — üç PNG'yi Read ile aç. Kontrol: 1280×720; ana ekranda solda kesim, ortada kusur kutulu kart, sağda ShuffleNetV2 tahmini ("gercek: short -> YANLIS", tahmin copper) ve 6 modelin ms sütunu dolu; şablon ekranında kart ve şablon yan yana; 6 model ekranında altı kart, kutular yeşil/kırmızı. Boş ya da siyah görüntü = başarısız.

- [ ] **Step 4: Testler ve commit**

```bash
.venv/bin/python -m pytest -q
git add rapor/sekiller.py rapor/final/sekiller/demo_*.png
git commit -m "rapor: demo ekranlari (ana, sablon, 6 model) sekilleri" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Typst iskeleti, ortak yardımcılar, sayfa görüntüleme

**Files:**
- Create: `rapor/final/main.typ`, `rapor/final/ortak.typ`, `rapor/final/bolumler/00_ozet.typ`, `01_giris.typ`, `02_literatur.typ`, `03_yontem.typ`, `04_sonuclar.typ`, `05_tartisma.typ`, `06_demo.typ`, `07_sinirliliklar.typ`, `08_sonuc.typ`, `09_sorular.typ`, `10_ekler.typ`, `rapor/final/kaynaklar.bib`, `rapor/sayfalar.swift`

**Interfaces:**
- Consumes: `rapor/final/veri/sayilar.json`, `rapor/final/sekiller/*.png`.
- Produces (bölüm dosyaları kullanır, her bölüm dosyası `#import "../ortak.typ": *` ile başlar):
  - `S` — sayilar.json sözlüğü
  - `onolcum` — "ön ölçüm" üst işareti içeriği
  - `dogruluk-tablosu()`, `verim-tablosu()`, `haric-tablosu()`, `recall-tablosu()`, `kume-tablosu()` — `table` döndürür
  - `sekil(yol, aciklama, genislik: 100%, etiket)` — yok; bunun yerine Typst'in `#figure(image(...), caption: [...]) <etiket>` doğrudan kullanılır

- [ ] **Step 1: `rapor/final/ortak.typ`**

```typ
// Tum bolumlerin paylastigi veriler ve tablolar. Sayilar rapor/sekiller.py'nin urettigi
// sayilar.json'dan gelir; elle sayi yazma.
#let S = json("/rapor/final/veri/sayilar.json")
#let onolcum = super[\*]

#let _baslik(..h) = table.header(..h.pos().map(x => text(weight: "bold", x)))
#let _ayar = (stroke: none, inset: (x: 5pt, y: 3.5pt))

#let dogruluk-tablosu() = table(
  .._ayar, columns: 5, align: (left, center, center, center, center),
  table.hline(),
  _baslik([Model], [Accuracy (%)], [Precision (%)], [Recall (%)], [Macro-F1 (%)]),
  table.hline(stroke: 0.5pt),
  ..S.ana.map(r => (r.model, r.acc, r.precision, r.recall, r.f1)).flatten(),
  table.hline(),
)

#let verim-tablosu() = table(
  .._ayar, columns: 5, align: (left, center, center, center, center),
  table.hline(),
  _baslik([Model], [Parametre (M)], [Boyut (MB)], [Süre (ms)#onolcum], [FPS#onolcum]),
  table.hline(stroke: 0.5pt),
  ..S.ana.map(r => (r.model, r.params, r.boyut, r.ms, r.fps)).flatten(),
  table.hline(),
)

#let haric-tablosu() = {
  let orij = S.ana.map(r => (r.model, r.acc))
  table(
    .._ayar, columns: 3, align: (left, center, center),
    table.hline(),
    _baslik([Model], [Acc, orijinal test (%)], [Acc, 44000020 hariç (%)]),
    table.hline(stroke: 0.5pt),
    ..S.haric.enumerate().map(((i, r)) => (r.model, orij.at(i).at(1), r.acc)).flatten(),
    table.hline(),
  )
}

#let recall-tablosu() = table(
  .._ayar, columns: 1 + S.siniflar.len(), align: (left,) + (center,) * S.siniflar.len(),
  table.hline(),
  _baslik([Model], ..S.siniflar.map(s => [#s])),
  table.hline(stroke: 0.5pt),
  ..S.recall_sinif.pairs().map(((m, d)) => (m,) + S.siniflar.map(s => d.at(s))).flatten(),
  table.hline(),
)

#let kume-tablosu() = table(
  .._ayar, columns: 3 + S.siniflar.len(), align: (left,) + (center,) * (2 + S.siniflar.len()),
  table.hline(),
  _baslik([Küme], [Görüntü], [Kusur], ..S.siniflar.map(s => [#s])),
  table.hline(stroke: 0.5pt),
  ..("train", "val", "test").map(k => {
    let d = S.kume.at(k)
    (k, str(d.goruntu), str(d.toplam)) + S.siniflar.map(s => str(d.at(s)))
  }).flatten(),
  table.hline(),
)
```
Not: `haric-tablosu` iki tabloyu aynı model sırasıyla eşler; `analiz/ana_tablo.csv` ile `ana_tablo_haric.csv` aynı sıradadır (Task 2 Step 4'te `S.ana` ve `S.haric` model sıralarını karşılaştır; farklıysa eşlemeyi model adına göre yap).

- [ ] **Step 2: `rapor/final/main.typ`**

```typ
#import "ortak.typ": *

#set document(title: "Altı Hafif Mimarinin PCB Kusur Sınıflandırmasında Aynı Koşullarda Karşılaştırılması",
              author: ("Beray Tezcan", "Yusuf Görkem Kızılay", "Alperen Ağırman"))
#set page(paper: "a4", margin: (x: 2.4cm, y: 2.5cm))
#set text(lang: "tr", size: 11pt)
#set par(justify: true, leading: 0.68em, spacing: 1.1em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set block(above: 1.6em, below: 0.9em)
#show figure.caption: set text(size: 9.5pt)
#show figure.where(kind: table): set figure.caption(position: top)
#show link: set text(fill: rgb("#1f50b4"))

// ---- Kapak ----
#page(numbering: none)[
  #v(5cm)
  #align(center)[
    #text(20pt, weight: "bold")[Altı Hafif Mimarinin PCB Kusur Sınıflandırmasında \ Aynı Koşullarda Karşılaştırılması]
    #v(0.8cm)
    #text(14pt)[Final Ön Rapor]
    #v(2.5cm)
    #text(12pt)[Grup 4]
    #v(0.3cm)
    #text(12pt)[Beray Tezcan · Yusuf Görkem Kızılay · Alperen Ağırman]
    #v(3cm)
    #text(11pt)[8 Aralık 2026]
  ]
]

#set page(numbering: "1")
#counter(page).update(1)

#include "bolumler/00_ozet.typ"
#outline(title: "İçindekiler", indent: auto)
#pagebreak()

#include "bolumler/01_giris.typ"
#include "bolumler/02_literatur.typ"
#include "bolumler/03_yontem.typ"
#include "bolumler/04_sonuclar.typ"
#include "bolumler/05_tartisma.typ"
#include "bolumler/06_demo.typ"
#include "bolumler/07_sinirliliklar.typ"
#include "bolumler/08_sonuc.typ"
#include "bolumler/09_sorular.typ"

#bibliography("kaynaklar.bib", title: "Kaynakça", style: "ieee")

#pagebreak()
#set heading(numbering: "A.1", supplement: [Ek])
#counter(heading).update(0)
#include "bolumler/10_ekler.typ"
```

- [ ] **Step 3: Bölüm dosyalarını iskelet olarak oluştur.** Her `bolumler/NN_*.typ` dosyası:

```typ
#import "../ortak.typ": *

= <Bölüm başlığı>

Bu bölüm henüz yazılmadı.
```
Başlıklar: `00_ozet.typ` → `#heading(numbering: none, outlined: false)[Özet]` (numarasız), `01` Giriş, `02` Literatür, `03` Veri ve Yöntem, `04` Sonuçlar, `05` Tartışma, `06` Canlı Demo, `07` Sınırlılıklar ve Sonraki Adımlar, `08` Sonuç, `09` Görüşünüzü Almak İstediğimiz Konular, `10_ekler.typ` → `= Hata galerisi`, `= Model bazında karışıklık matrisleri`, `= Çalıştırma ve repo`.
`03_yontem.typ` iskeletine tablo denemesi olarak `#figure(kume-tablosu(), caption: [Küme sayıları.]) <tab-kume>` ekle; `04_sonuclar.typ`'ye `#figure(dogruluk-tablosu(), caption: [Deneme.])`.
`kaynaklar.bib` şimdilik tek kayıt:

```bibtex
@misc{tang2019deeppcb,
  author = {Tang, Sanli and He, Fan and Huang, Xiaolin and Yang, Jie},
  title = {Online {PCB} Defect Detector On A New {PCB} Defect Dataset},
  year = {2019},
  eprint = {1902.06197},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/1902.06197}
}
```
ve `01_giris.typ`'de bir `@tang2019deeppcb` atfı (kaynakça boş kalmasın).

- [ ] **Step 4: `rapor/sayfalar.swift`**

```swift
// PDF sayfalarini PNG'ye cevirir (yalnizca macOS; rapor gozle denetimi icin).
// Kullanim: swift rapor/sayfalar.swift <pdf> <cikti_klasoru> [olcek]
import AppKit
import PDFKit

let a = CommandLine.arguments
guard a.count >= 3, let doc = PDFDocument(url: URL(fileURLWithPath: a[1])) else {
    print("Kullanim: swift rapor/sayfalar.swift <pdf> <klasor> [olcek]"); exit(1)
}
let olcek = a.count > 3 ? CGFloat(Double(a[3]) ?? 1.5) : 1.5
let klasor = URL(fileURLWithPath: a[2])
try? FileManager.default.createDirectory(at: klasor, withIntermediateDirectories: true)
for i in 0..<doc.pageCount {
    let sayfa = doc.page(at: i)!
    let r = sayfa.bounds(for: .mediaBox)
    let img = sayfa.thumbnail(of: NSSize(width: r.width * olcek, height: r.height * olcek), for: .mediaBox)
    let png = NSBitmapImageRep(data: img.tiffRepresentation!)!.representation(using: .png, properties: [:])!
    try! png.write(to: klasor.appendingPathComponent(String(format: "sayfa_%02d.png", i + 1)))
}
print("\(doc.pageCount) sayfa yazildi: \(klasor.path)")
```

- [ ] **Step 5: Derle ve bak**

```bash
typst compile --root . rapor/final/main.typ rapor/final/PCB_final_on_rapor.pdf
swift rapor/sayfalar.swift rapor/final/PCB_final_on_rapor.pdf "$TMPDIR/rapor_sayfalar"
```
Expected: derleme uyarısız/hatasız. Sayfa PNG'lerini Read ile aç: kapak ortalı ve Türkçe karakterler doğru; içindekiler var; küme tablosunda train 850/5814, val 150/1059, test 500/3140; doğruluk tablosunda 6 satır, `98,84 ± 0,08` biçimi; "Tablo 1"/"Şekil" Türkçe ön ekleri; kaynakçada Tang 2019.

- [ ] **Step 6: Commit**

```bash
git add rapor/final/main.typ rapor/final/ortak.typ rapor/final/bolumler rapor/final/kaynaklar.bib rapor/sayfalar.swift rapor/final/PCB_final_on_rapor.pdf
git commit -m "rapor: Typst iskeleti, otomatik tablolar ve sayfa goruntuleme" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: PDF sayı denetimi (`rapor/kontrol.py`)

**Files:**
- Create: `rapor/kontrol.py`
- Test: `tests/test_kontrol.py`

**Interfaces:**
- Consumes: `rapor.sekiller.csv_oku`, `rapor.sekiller.ort_std`.
- Produces: `normalize(metin) -> str`; `beklenen_degerler(ana, haric) -> list[(model, ad, deger)]`; `eksik_degerler(metin, beklenen) -> list[(model, ad, deger)]`; komut: `.venv/bin/python -m rapor.kontrol <pdf>` (çıkış kodu 0/1).

- [ ] **Step 1: Başarısız test** — `tests/test_kontrol.py`

```python
from rapor.kontrol import beklenen_degerler, eksik_degerler, normalize


def _satir(model, acc, std):
    return {"model": model, "accuracy_ort": acc, "accuracy_std": std, "f1_ort": acc, "f1_std": std}


def test_normalize_bosluk_ve_arti_eksi():
    assert normalize("98,84±0,08\n  x") == "98,84 ± 0,08 x"
    assert normalize("98,84 ±\n0,08") == "98,84 ± 0,08"


def test_eksik_degerler():
    beklenen = beklenen_degerler([_satir("M1", "98.84", "0.08")], [_satir("M1", "98.94", "0.04")])
    assert len(beklenen) == 3
    metin = "Tablo M1 98,84 ± 0,08 ve 98,84±0,08\nhariç 98,94 ±\n0,04"
    assert eksik_degerler(metin, beklenen) == []
    assert eksik_degerler("yalnizca 98,84 ± 0,08", beklenen) == [("M1", "acc (44000020 hariç)", "98,94 ± 0,04")]
```

- [ ] **Step 2: Başarısız olduğunu gör**

Run: `.venv/bin/python -m pytest tests/test_kontrol.py -q`
Expected: FAIL — `No module named 'rapor.kontrol'`.

- [ ] **Step 3: Uygula** — `rapor/kontrol.py`

```python
"""Derlenen rapordaki ana tablo degerlerini analiz/*.csv ile karsilastirir.

Calistirma (proje kokunden):
    .venv/bin/python -m rapor.kontrol rapor/final/PCB_final_on_rapor.pdf
"""
import re
import sys

from rapor.sekiller import csv_oku, ort_std


def normalize(metin):
    metin = re.sub(r"\s*±\s*", " ± ", metin.replace(" ", " "))
    return re.sub(r"\s+", " ", metin).strip()


def beklenen_degerler(ana, haric):
    b = []
    for r in ana:
        b.append((r["model"], "acc", ort_std(r["accuracy_ort"], r["accuracy_std"])))
        b.append((r["model"], "f1", ort_std(r["f1_ort"], r["f1_std"])))
    for r in haric:
        b.append((r["model"], "acc (44000020 hariç)", ort_std(r["accuracy_ort"], r["accuracy_std"])))
    return b


def eksik_degerler(metin, beklenen):
    n = normalize(metin)
    return [(m, ad, d) for m, ad, d in beklenen if d not in n]


def main():
    from pypdf import PdfReader

    yol = sys.argv[1] if len(sys.argv) > 1 else "rapor/final/PCB_final_on_rapor.pdf"
    metin = "\n".join(s.extract_text() or "" for s in PdfReader(yol).pages)
    beklenen = beklenen_degerler(csv_oku("analiz/ana_tablo.csv"), csv_oku("analiz/ana_tablo_haric.csv"))
    eksik = eksik_degerler(metin, beklenen)
    for m, ad, d in eksik:
        print(f"EKSIK: {m} {ad} = {d}")
    print(f"{len(beklenen) - len(eksik)}/{len(beklenen)} deger raporda bulundu")
    sys.exit(1 if eksik else 0)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Testler ve gerçek PDF**

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m rapor.kontrol rapor/final/PCB_final_on_rapor.pdf
```
Expected: tüm testler geçer. İskelette yalnızca doğruluk tablosu olduğundan `haric` değerleri ve F1'in bir kısmı EKSIK çıkabilir; bu beklenen durumdur (Task 9 sonunda 18/18 olmalı). Acc değerleri bulunmalı; bulunmuyorsa pypdf metnine bak (`print(metin[:2000])`) ve `normalize`'ı düzelt.

- [ ] **Step 5: Commit**

```bash
git add rapor/kontrol.py tests/test_kontrol.py
git commit -m "rapor: PDF sayi denetimi (kontrol.py, testli)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Kaynakça (`kaynaklar.bib`) ve yayın yeri doğrulaması

**Files:**
- Modify: `rapor/final/kaynaklar.bib`

**Interfaces:**
- Produces: aşağıdaki BibTeX anahtarları (bölüm görevleri yalnızca bunları kullanır; bir kaynak eklemek gerekirse buraya eklenir):

| Anahtar | Kaynak (literatür raporu Kaynakça no.) |
|---|---|
| `tang2019deeppcb` | 1 (‡ arXiv) |
| `deeppcb_repo` | 2 |
| `du2023yolombbi` | 3 |
| `kiobya2024` | 4 |
| `liu2024yolobfrv` | 5 |
| `song2025yolohdew` | 7 |
| `elsharkawy2025yolov11` | 8 |
| `chen2025msyolo` | 9 |
| `zhong2026yolosam` | 10 |
| `edula2026refdiffnet` | 11 (‡) |
| `yuan2024lwyolo` | 12 |
| `albalooshi2026pcbvisionnet` | 15 (§) |
| `sudeepsamarth_github` | 16 (‡) |
| `asuti2026tribrid` | 17 (‡) |
| `huang2019pku` | 18 |
| `liao2021yolov4mn3` | 22 |
| `wang2025ldlf` | 23 |
| `hu2026microdetr` | 25 |
| `howard2017mobilenets` | 27 |
| `sandler2018mobilenetv2` | 28 |
| `howard2019mobilenetv3` | 29 |
| `ma2018shufflenetv2` | 30 |
| `qin2024mobilenetv4` | 31 |
| `li2022efficientformer` | 32 |
| `wightman2021resnet` | 33 |
| `timm_repo` | 34 |
| `mcnemar1947` | 35 |
| `dietterich1998` | 36 |
| `holm1979` | 37 |
| `bouthillier2021` | 38 |
| `selvaraju2017gradcam` | 40 |
| `muller2019labelsmoothing` | 41 |
| `bussola2021leakage` | 42 |
| `kapoor2023leakage` | 43 |
| `bolya2020tide` | 44 |
| `lv2024dspcbsd` | Lv ve ark., *Scientific Data* 2024, DOI 10.1038/s41597-024-03656-8 (araştırma notlarından) |
| `ling2023survey` | Ling ve Isa, *IEEE Access* 11:15921–15944, 2023, DOI 10.1109/ACCESS.2023.3245093 (notlardan) |

- [ ] **Step 1: Yayın yerlerini doğrula** — WebSearch (mode "standard") ile ShuffleNetV2 → ECCV 2018 (LNCS 11218), MobileNetV4 → ECCV 2024, EfficientFormer → NeurIPS 2022 sayfalarını bul; bulunan resmi sayfanın (ecva.net, proceedings.neurips.cc, Springer) URL'sini not et. Doğrulanamayan olursa BibTeX'te `@misc` + arXiv olarak bırak ve `note = {yayın yeri doğrulanamadı}` ekle.

- [ ] **Step 2: `kaynaklar.bib`'i yaz** — tablodaki her anahtar için literatür raporunun Kaynakça satırındaki yazar/yıl/başlık/yayın yeri/DOI bilgileriyle bir kayıt. Dergi makalesi `@article` (`journal`, `volume`, `number`, `pages`, `doi`), bildiri `@inproceedings` (`booktitle`), arXiv/GitHub `@misc` (`url`, gerekirse `eprint`). Yazar listesi raporda "ve ark." diye kısaltılmışsa yalnızca raporda yazan yazarları gir ve `and others` ekle; uydurma yazar ekleme. İşaretli kaynaklarda (‡ hakemsiz, § tutarsız) `note` alanına Türkçe kısa not yaz (ör. `note = {Hakemsiz arXiv ön baskısı}`). Örnek:

```bibtex
@article{kiobya2024,
  author = {Kiobya, Tito and Zhou, Junlin and Maiseli, Baraka and Khan, Maqbool},
  title = {Attentive context and semantic enhancement mechanism for printed circuit board defect detection with two-stage and multi-stage object detectors},
  journal = {Scientific Reports},
  volume = {14},
  pages = {18124},
  year = {2024},
  doi = {10.1038/s41598-024-69207-8}
}
```
(Yazarların ilk adlarını yalnızca notlarda/raporda geçiyorsa yaz; geçmiyorsa baş harf kullan.)

- [ ] **Step 3: Derle** — geçici olarak `01_giris.typ` iskeletine `#cite(<kiobya2024>)` gibi birkaç atıf ekleyip `typst compile` çalıştır; BibTeX ayrıştırma hatası olmamalı. Geçici atıfları sil (gerçek atıflar bölüm görevlerinde gelir; Typst yalnızca atıf yapılanları listeler).

- [ ] **Step 4: Commit**

```bash
git add rapor/final/kaynaklar.bib
git commit -m "rapor: kaynakca (yayin yerleri dogrulandi)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Bölüm 3 — Veri ve Yöntem

**Files:**
- Modify: `rapor/final/bolumler/03_yontem.typ`

**Interfaces:**
- Consumes: `S`, `kume-tablosu()`, `/rapor/final/sekiller/ornek_kesimler.png`, bib anahtarları.
- Produces: etiketler `<sec-yontem>`, `<tab-kume>`, `<fig-ornekler>`, `<sec-hiz-protokol>` (Tartışma ve Giriş atıf yapar).

İçerik (alt başlıklar ve zorunlu bilgiler; düzyazı, ~2,5 sayfa):

- [ ] **Step 1: 3.1 DeepPCB** — 1.500 görüntü çifti (test + hatasız şablon), 640×640, ikili (siyah-beyaz), 6 kusur türü, resmi ayrım `trainval.txt` 1.000 / `test.txt` 500 @tang2019deeppcb @deeppcb_repo; kusurların bir kısmı yapay olarak eklenmiş (README); yalnızca araştırma amaçlı kullanım. Etiket biçimi `x1 y1 x2 y2 tür`.
- [ ] **Step 2: 3.2 Kesim** — kusuru ortalayan kare pencere, kenar = max(64, 1,6 × kutunun uzun kenarı), 224×224'e büyütme; kutular DeepPCB etiketlerinden gelir, model kusur bulmaz. `#figure(image("/rapor/final/sekiller/ornek_kesimler.png", width: 80%), caption: [Her sınıftan dört test kesimi (224×224).]) <fig-ornekler>`. Kod: `prepare_deeppcb.py`; sonuç sayıları birebir yeniden üretilebilir.
- [ ] **Step 3: 3.3 Kümeler ve sızıntı** — `test.txt` → test (dokunulmaz); `trainval.txt` görüntü düzeyinde %85/%15 train/val (seed 0). Aynı karttan kesimler iki kümeye düşmez; neden önemli: kesim düzeyinde rastgele ayrım skorları şişirir @bussola2021leakage @kapoor2023leakage. `#figure(kume-tablosu(), caption: [Kümelerdeki görüntü ve kusur sayıları.]) <tab-kume>`.
- [ ] **Step 4: 3.4 Eğitim koşulları** — 6 model ve kaynakları (`timm`: `mobilenetv1_100.ra4_e3600_r224_in1k`, `mobilenetv2_100.ra_in1k`, `mobilenetv3_large_100.ra_in1k`, `mobilenetv4_conv_small.e2400_r224_in1k`, `efficientformer_l1.snap_dist_in1k`; `torchvision`: `shufflenet_v2_x1_0` IMAGENET1K_V1), hepsi ImageNet ön eğitimli, son katman 6 sınıfa değiştirilip tüm ağ ince ayarlanır. Ortak koşullar `S.kosullar`'dan: `#S.kosullar.epochs` epoch, batch `#S.kosullar.batch`, öğrenme oranı 10#super[−3], AdamW (weight decay 0,05) + OneCycle, label smoothing 0,1 @muller2019labelsmoothing, ImageNet normalizasyonu. Artırma: yatay/dikey çevirme, 0/90/180/270° dönüş ve `RandomResizedCrop` (ölçek 0,8–1,0, oran 0,9–1,1); renk artırma yok (görüntüler ikili). RandomResizedCrop gerekçesi: farklı büyüklükteki kusurlara dayanıklılık; kusur kesimde ortalandığı için kadrajdan çıkmaz; val/test'e uygulanmaz; tüm modellerde aynı. Bir modele özel ayar yapılmadı. Model seçimi val doğruluğuyla; test her model ve seed için bir kez ölçüldü. Eğitim Kaggle T4 GPU'da, seed 42, 43, 44.
- [ ] **Step 5: 3.5 Değerlendirme** — Accuracy, macro Precision/Recall/F1, karışıklık matrisi; 3 seed ortalaması ± standart sapma @bouthillier2021. Model çiftleri: kesin (binom) McNemar testi @mcnemar1947 @dietterich1998, her seed'de 15 çift, Holm düzeltmesi @holm1979, α = 0,05. Duyarlılık analizi: 44000020 hariç (gerekçe Bölüm 5'te).
- [ ] **Step 6: 3.6 Hız ölçüm protokolü `<sec-hiz-protokol>`** — ONNX (opset 18, ağırlıklar tek dosyada), ONNX Runtime #S.onnxruntime, CPU, `#S.threads` iş parçacığı, batch 1, 224×224, ısınmadan sonra `#S.runs` tekrarın medyanı; cihaz `#S.cihaz`. Açıkça: bu değerler pilde, diğer uygulamalar açıkken alınmış **ön ölçüm**; kesin ölçüm canlı demonun yapılacağı bilgisayarda (adaptör takılı, diğer uygulamalar kapalı, 3 koşunun medyanı) yapılacak ve tablo otomatik güncellenecek. Parametre ve boyut 6 sınıflı başla ölçülür (ImageNet sürümlerinden küçük).
- [ ] **Step 7: 3.7 Grad-CAM** @selvaraju2017gradcam — son özellik haritası (`timm` `forward_features`; ShuffleNetV2 `conv5`; EfficientFormer'da (B, N, C) token dizisi kareye çevrilir).
- [ ] **Step 8: Derle, sayfalara bak, commit**

```bash
typst compile --root . rapor/final/main.typ rapor/final/PCB_final_on_rapor.pdf
swift rapor/sayfalar.swift rapor/final/PCB_final_on_rapor.pdf "$TMPDIR/rapor_sayfalar"
git add rapor/final/bolumler/03_yontem.typ rapor/final/PCB_final_on_rapor.pdf
git commit -m "rapor: veri ve yontem bolumu" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
Sayfa PNG'lerinde: tablo taşmıyor, şekil okunuyor, atıflar [n] olarak çözülmüş.

---

### Task 8: Bölüm 4 — Sonuçlar

**Files:**
- Modify: `rapor/final/bolumler/04_sonuclar.typ`

**Interfaces:**
- Consumes: `dogruluk-tablosu()`, `verim-tablosu()`, `recall-tablosu()`, `S.mcnemar`, `S.ozet`, şekiller `/rapor/final/sekiller/karisiklik_toplam.png`, `/analiz/mcnemar.png`, `/rapor/final/sekiller/dogruluk_gecikme.png`, `/cikti/gradcam.png`, `/analiz/gradcam_hatalar.png`.
- Produces: etiketler `<tab-dogruluk>`, `<tab-verim>`, `<tab-recall>`, `<fig-karisiklik>`, `<fig-mcnemar>`, `<fig-hiz>`, `<fig-gradcam>`, `<fig-gradcam-hata>`.

- [ ] **Step 1: 4.1 Sınıflandırma başarımı** — `#figure(dogruluk-tablosu(), caption: [Test başarımı (orijinal test kümesi, 3.140 kesim; 3 seed ortalaması ± standart sapma).]) <tab-dogruluk>`. Metin: doğruluklar dar bir aralıkta (en yüksek `#S.ozet.en_dogru`); seed'e göre sıralama değişiyor (seed 42'de EfficientFormer-L1, 43'te ShuffleNetV2 birinci); sapmalar 0,07–0,15 puan. Sayıları metne elle yazma; tabloya atıf yap (`@tab-dogruluk`).
- [ ] **Step 2: 4.2 Sınıf bazında** — `#figure(recall-tablosu(), caption: [Sınıf bazında recall (%), 3 seed ortalaması.]) <tab-recall>`; `#figure(image("/rapor/final/sekiller/karisiklik_toplam.png", width: 70%), caption: [Altı modelin toplam karışıklık matrisi (seed 42, 6 × 3.140 tahmin). Köşegen (doğru) gri; renk yalnızca hataları gösterir.]) <fig-karisiklik>`. Metin: en zayıf sınıf çoğu modelde `short`; en sık karışıklıklar mousebite↔open, short→pinhole, short→open, spur→short (bunları matristen okuyup doğrula; farklıysa matristekini yaz).
- [ ] **Step 3: 4.3 Anlamlılık** — `#figure(image("/analiz/mcnemar.png", width: 75%), caption: [Seed 42 için McNemar testi, Holm düzeltmeli p-değerleri.]) <fig-mcnemar>`. Metin `S.mcnemar`'dan üretilir:

```typ
#let anlamli = S.mcnemar.pairs().filter(((s, c)) => c.len() > 0)
Holm düzeltmesinden sonra 15 çiftin hiçbiri seed'lerin en az ikisinde anlamlı değildir.
#for (s, c) in anlamli [
  Yalnızca #s.slice(1) seed'inde #c.map(((a, b, p)) => [#a–#b (p = #p)]).join([ ve ]) anlamlıdır.
]
44000020 hariç tutulunca anlamlı çift sayısı:
#S.mcnemar_haric.values().map(c => c.len()).sum(default: 0).
```
(Son cümleyi düzgün Türkçeyle yaz: sayı 0 ise "hiçbir seed'de hiçbir çift anlamlı değildir".) Sonuç cümlesi: doğruluk farkları tutarlı biçimde anlamlı değil.
- [ ] **Step 4: 4.4 Hız ve boyut** — `#figure(verim-tablosu(), caption: [Model boyutu ve CPU çıkarım süresi. #onolcum Ön ölçüm: #S.cihaz, pilde, #S.threads iş parçacığı, tek görüntü; kesin ölçüm demo bilgisayarında yapılacak.]) <tab-verim>`; `#figure(image("/rapor/final/sekiller/dogruluk_gecikme.png", width: 80%), caption: [Doğruluk–gecikme ilişkisi (gecikme ön ölçüm).]) <fig-hiz>`. Metin: `#S.ozet.en_hizli`, `#S.ozet.en_dogru`'dan istatistiksel olarak ayırt edilemeyen doğruluğa yaklaşık `#S.ozet.param_kat` kat daha az parametre ve yaklaşık `#S.ozet.hiz_kat` kat daha kısa sürede ulaşıyor (ön ölçüm).
- [ ] **Step 5: 4.5 Grad-CAM** — `#figure(image("/cikti/gradcam.png", width: 100%), caption: [...]) <fig-gradcam>` (12 doğru örnek × 6 model; odak kusur üzerinde; MobileNetV3/V4'te daha dar, ShuffleNetV2 ve EfficientFormer'da daha geniş — şekle bakıp doğrula); `#figure(image("/analiz/gradcam_hatalar.png", width: 100%), caption: [...]) <fig-gradcam-hata>` (en zor 8 hata). Olasılıkların ~%91–93'te toplanması label smoothing'in sonucu (0,9 + 0,1/6 ≈ 0,917), belirsizlik değil @muller2019labelsmoothing.
- [ ] **Step 6: Derle, denetle, bak, commit**

```bash
typst compile --root . rapor/final/main.typ rapor/final/PCB_final_on_rapor.pdf
.venv/bin/python -m rapor.kontrol rapor/final/PCB_final_on_rapor.pdf
swift rapor/sayfalar.swift rapor/final/PCB_final_on_rapor.pdf "$TMPDIR/rapor_sayfalar"
git add rapor/final/bolumler/04_sonuclar.typ rapor/final/PCB_final_on_rapor.pdf
git commit -m "rapor: sonuclar bolumu" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
`kontrol` bu aşamada acc ve f1 için 12/12 bulmalı (hariç değerleri Task 9'da gelir).

---

### Task 9: Bölüm 2 (Literatür) ve Bölüm 5 (Tartışma)

**Files:**
- Modify: `rapor/final/bolumler/02_literatur.typ`, `rapor/final/bolumler/05_tartisma.typ`

**Interfaces:**
- Consumes: `haric-tablosu()`, `S`, bib anahtarları, `reports/DeepPCB literatür karşılaştırması.md` (Tablo 1–5 ve metin), `research_notes/DeepPCB literatür karşılaştırması/*.md`.
- Produces: etiketler `<sec-literatur>`, `<tab-lit-tespit>`, `<tab-lit-sinif>`, `<tab-mimari>`, `<sec-tartisma>`, `<tab-haric>`, `<tab-lit-karsilastirma>`.

- [ ] **Step 1: 2.1 DeepPCB ve tespit çalışmaları (~1 sayfa)** — orijinal çalışma (şablon + test farkı, GPP, %98,6 mAP @ 62 FPS, IoU > 0,33) @tang2019deeppcb. Tablo `<tab-lit-tespit>`: literatür raporundaki Tablo 1'den 6–8 satır (Tang 2019, Kiobya 2024, YOLO-MBBi, YOLO-BFRV, YOLO-HDEW, YOLOv11-PCB, YOLO-SAM, RefDiffNet); sütunlar: Çalışma, Model, Ayrım, mAP@0.5, mAP@0.5:0.95, Hız/donanım. Sayılar raporla birebir, işaretler (†‡§) korunur; tablo altına işaret açıklaması. Metin: mAP@0.5 %96–99,3 bandında doymuş; resmi 1.000/500 ayrımını açıkça kullanan az (Kiobya); aynı YOLOv8 farklı makalelerde %92,6–99,05 → aynı koşullarda karşılaştırmanın gerekçesi.
- [ ] **Step 2: 2.2 Kesim sınıflandırması (~0,5 sayfa)** — Tablo `<tab-lit-sinif>`: PCBVisionNet (DeepPCB, görüntü/karo, %98,27 §), Sudeep-Samarth (DeepPCB, kart düzeyi 80/20, MobileNetV2 %98,83 ‡), Huang & Wei (PKU, %97,74 — "precision" adıyla verilen aslında recall), TRIBRID (PKU, kesim düzeyinde rastgele ayrım, %99,32–100 ‡). Sütunlar: Çalışma, Veri seti, Örnek birimi, Ayrım, Sonuç, Bizimle karşılaştırılabilirlik. "Bulduğumuz kadarıyla resmi görüntü düzeyi ayrımla DeepPCB kesimlerini sınıflandıran hakemli yayın yok."
- [ ] **Step 3: 2.3 Hafif mimariler (~1 sayfa)** — her model 1–2 cümle (V1 derinlemesine ayrılabilir evrişim; V2 ters artık + doğrusal darboğaz; V3 NAS + SE + h-swish; V4 UIB, evrensel donanım; ShuffleNetV2 kanal karıştırma, bellek erişimi kuralları, FLOPs dolaylı ölçüt; EfficientFormer gecikme odaklı ViT tasarımı) ve atıfları. Tablo `<tab-mimari>`: Model, Ağırlık etiketi, ImageNet top-1 (etiket, timm/torchvision), Parametre (ImageNet, M), Orijinal makale top-1 — değerler literatür raporundaki Tablo 4'ten. Not: PCB literatüründe bu mimariler çoğunlukla dedektör omurgası; incelediğimiz PCB yayınlarında EfficientFormer bulunamadı, MobileNetV4 yalnızca omurga; CPU/ONNX Runtime gecikmesi bildiren PCB çalışması bulunamadı.
- [ ] **Step 4: 5.1 Doğruluk mu, hız mı?** — farklar anlamlı değil (@fig-mcnemar) → seçim hız ve boyutla; ShuffleNetV2 / MobileNetV4-Conv-S öne çıkıyor; EfficientFormer-L1 en yüksek ortalama ama en yavaş (ön ölçüm).
- [ ] **Step 5: 5.2 FLOPs ve gerçek gecikme** — sıralama mimari makalelerinin kendi mobil CPU ölçümleriyle uyumlu: EfficientFormer-L1 iPhone 12 CPU'sunda 11,5 ms vs MobileNetV2 8,0 ms (yalnızca NPU'da hızlı) @li2022efficientformer; ShuffleNetV2'nin bellek erişimi kuralları @ma2018shufflenetv2; MobileNetV4 Pixel 6 CPU Conv-S 2,4 ms @qin2024mobilenetv4. MobileNetV3-L'nin V2'den yavaş çıkması: SE ve h-swish'in ONNX Runtime CPU'da verimsiz olması **ölçülmemiş bir hipotez** olarak yazılır.
- [ ] **Step 6: 5.3 Hata analizi** — seed 42: 94 görüntüde en az bir model yanıldı, 9'unda altısı da (`analiz/hatalar_s42.csv`'den yeniden say ve doğrula); hatalar 44000 grubunda yoğun (test kesimlerinin %12'si, hatalı görüntülerin %43'ü); bazı "short" etiketli kesimlere 6 model de %91–92 güvenle "copper" diyor (olası etiket hatası, @fig-gradcam-hata); kenara yakın kusurlarda kesim neredeyse boş, modeller kararsız (%26–44). Hata galerisi Ek A.
- [ ] **Step 7: 5.4 Veri kalitesi: 44000020** — görüntünün üzerine yeşil kutular ve sınıf adları çizilmiş; 3.001 kaynak görüntü renk taramasıyla tarandı, yalnızca bu; 9 test kesimi; seed 42'de modeller bunlarda 30/54 hata (V3-L 9/9). `#figure(haric-tablosu(), caption: [Duyarlılık analizi: 44000020 kartı hariç (3.131 kesim).]) <tab-haric>`. Hariç tutulunca sıralamanın altında küçük değişiklik, hiçbir çift anlamlı değil. "İncelediğimiz yayınlarda bu bulgu geçmiyor; DeepPCB'nin GitHub issue sayfası taranmadı." Bu bölümde 44000020 görüntüsünün kendisini göstermek için `demo_ana`/hata galerisine atıf yeterli (ayrı görüntü dosyası yok).
- [ ] **Step 8: 5.5 Literatürle karşılaştırma** — Tablo `<tab-lit-karsilastirma>`: literatür raporundaki Tablo 3'ün kısaltılmışı (bizim 6 model `S.ana`'dan `r.acc`, yanında Sudeep-Samarth, PCBVisionNet, Tang 2019 mAP, Kiobya mAP; "görev" sütunu: sınıflandırma / tespit). Literatür raporundaki Tablo 5 (bizim kurulum nerede daha sıkı, nerede daha kolay) düzyazı ya da küçük tablo: daha sıkı → resmi görüntü düzeyi ayrım, 3 seed, McNemar+Holm, CPU gecikmesi; daha kolay → GT kutuları hazır, yerelleştirme yok @bolya2020tide.
- [ ] **Step 9: Derle, denetle, bak, commit**

```bash
typst compile --root . rapor/final/main.typ rapor/final/PCB_final_on_rapor.pdf
.venv/bin/python -m rapor.kontrol rapor/final/PCB_final_on_rapor.pdf
swift rapor/sayfalar.swift rapor/final/PCB_final_on_rapor.pdf "$TMPDIR/rapor_sayfalar"
git add rapor/final/bolumler/02_literatur.typ rapor/final/bolumler/05_tartisma.typ rapor/final/PCB_final_on_rapor.pdf
git commit -m "rapor: literatur ve tartisma bolumleri" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
`kontrol` 18/18 bulmalı. Literatür tablolarındaki her sayıyı `reports/DeepPCB literatür karşılaştırması.md` ile karşılaştır.

---

### Task 10: Bölüm 6 (Demo), 7, 8, 9, 1 (Giriş), Özet ve Ekler

**Files:**
- Modify: `rapor/final/bolumler/00_ozet.typ`, `01_giris.typ`, `06_demo.typ`, `07_sinirliliklar.typ`, `08_sonuc.typ`, `09_sorular.typ`, `10_ekler.typ`

**Interfaces:**
- Consumes: önceki bölümlerin etiketleri; şekiller `/rapor/final/sekiller/demo_ana.png`, `demo_sablon.png`, `demo_alti.png`, `/analiz/hata_galerisi.png`, `/cikti/cm_<Model>.png`.
- Produces: tamamlanmış rapor.

- [ ] **Step 1: 06 Canlı Demo (~1 sayfa)** — demo laptop CPU'sunda ONNX Runtime ile çalışır; tek pencere (1280×720); test kesimleri sırayla gelir; `1–6` model, `n`/`p` sonraki/önceki, `b` tüm modelleri aynı kesimde ölç. Üç şekil:
  - `#figure(image("/rapor/final/sekiller/demo_ana.png"), caption: [Ana ekran: solda modelin gördüğü kesim, ortada kusurun geldiği kart (kalın kutu: gösterilen kusur), sağda seçili modelin tahmini ve altı modelin karşılaştırması. Bu örnekte etiket short, model copper diyor.]) <fig-demo-ana>`
  - `#figure(image("/rapor/final/sekiller/demo_sablon.png"), caption: [`t` tuşu: kusurlu kart hatasız şablonuyla yan yana.]) <fig-demo-sablon>`
  - `#figure(image("/rapor/final/sekiller/demo_alti.png"), caption: [`a` tuşu: aynı kartta altı modelin tahminleri (yeşil doğru, kırmızı yanlış) ve süreleri.]) <fig-demo-alti>`
  Altyazıları ekran görüntülerine bakarak doğrula (ör. gerçekten "copper" mı diyor). Kutular DeepPCB etiketlerinden; model yalnızca sınıflandırır. 44000020 demoda varsayılan olarak gösterilmez.
- [ ] **Step 2: 07 Sınırlılıklar ve sonraki adımlar** — GT kutuları hazır (yerelleştirme yok); tek veri seti (ikili, kısmen yapay kusurlar); hız ön ölçüm; tek eğitim ayarı (modellere özel ayar yok — bilinçli seçim); olası etiket hataları test kümesinde. Sonraki adımlar: kesin hız ölçümü (demo bilgisayarı), INT8 nicemleme (val ön denemesi: ShuffleNetV2 kayıpsız; MobileNetV2 her ayarda ~5 puan kayıp, çözülmedi — ön bulgu olarak), bozulmalara karşı sağlamlık testi, final rapor ve sunum.
- [ ] **Step 3: 08 Sonuç (~0,5 sayfa)** — 3–4 paragraf: aynı koşullarda altı model %98,5–99,1; farklar tutarlı biçimde anlamlı değil; seçimi hız/boyut belirliyor (ön ölçüme göre `#S.ozet.en_hizli`); literatürle aynı bantta ama görev farklı; veri kalitesi bulgusu.
- [ ] **Step 4: 09 Görüşünüzü almak istediğimiz konular** — numaralı liste, ara rapordaki 6 sorunun güncel hali:
  1. Görev tanımı: etiket kutusundan kesip sınıflandırma uygun mu, tespit de bekleniyor mu?
  2. Literatür: tespit mAP'i ile birebir karşılaştırılamıyor; Bölüm 2 ve 5.5'teki nitel karşılaştırma yeterli mi?
  3. 44000020: ana tabloda bırakıp duyarlılık tablosu vermek uygun mu?
  4. Hız: demo laptopu CPU'sunda ONNX Runtime, tek görüntü, sabit iş parçacığı; GPU ölçümü de istenir mi?
  5. Ek çalışmalar: INT8 ve sağlamlık testi değerlendirmede faydalı mı?
  6. Rapor ve sunum: bu rapordaki biçim ve uzunluk uygun mu; sunum süresi?
- [ ] **Step 5: 01 Giriş (~1 sayfa)** — PCB üretiminde otomatik optik muayene; gömülü/gerçek zamanlı kısıt → hafif mimariler; DeepPCB @tang2019deeppcb tespit veri seti, bu çalışma sınıflandırma (gerekçe: mimarileri aynı görevde, aynı girdiyle karşılaştırmak; tespit başlığı mimari farkını karıştırır). Katkılar (madde listesi, hocanın 6 isteğiyle eşleşik): aynı koşullarda 6 model; Accuracy/Precision/Recall/Macro-F1/karışıklık matrisi + 3 seed + McNemar; parametre/boyut/gecikme/FPS; Grad-CAM; görüntü düzeyi ayrım (sızıntı yok); literatür karşılaştırması. Ek: veri kalitesi bulgusu ve canlı demo. Son paragraf: rapor düzeni (bölüm atıflarıyla).
- [ ] **Step 6: Özet (~200 sözcük) + Anahtar kelimeler** — amaç, yöntem (6 model, aynı koşul, kesim sınıflandırması, resmi ayrım, 3 seed), sonuç (`S.ana`'dan doğruluk aralığını yazmak için en düşük ve en yüksek `acc`'yi elle değil tablo değerlerinden al: `#S.ana.map(r => r.acc)` içinden seçmek yerine metne "yaklaşık %98,5–99,1" yaz ve bunun `S.ana` ile tutarlı olduğunu kontrol et), anlamlılık sonucu, hız (ön ölçüm) ve veri kalitesi bulgusu. Anahtar kelimeler: PCB kusur sınıflandırması, DeepPCB, hafif sinir ağları, MobileNet, ShuffleNetV2, EfficientFormer, ONNX Runtime.
- [ ] **Step 7: 10 Ekler** — A: `#figure(image("/analiz/hata_galerisi.png"), caption: [Seed 42'de en çok modelin yanıldığı 24 test görüntüsü. Üstte gerçek sınıf ve yanılan model sayısı, altta yanılan modellerin tahmini.])`. B: altı `cm_<Model>.png` 2×3 ızgara (`#grid(columns: 2, ...)`), başlık "seed 42, test". C: çalıştırma komutları (CLAUDE.md "Çalıştırma sırası" + rapor üretimi), repo (gizli GitHub deposu, `v3-kart-literatur` etiketi), modeller GitHub Release'te.
- [ ] **Step 8: Derle, denetle, bak, commit**

```bash
typst compile --root . rapor/final/main.typ rapor/final/PCB_final_on_rapor.pdf
.venv/bin/python -m rapor.kontrol rapor/final/PCB_final_on_rapor.pdf
swift rapor/sayfalar.swift rapor/final/PCB_final_on_rapor.pdf "$TMPDIR/rapor_sayfalar"
git add rapor/final/bolumler rapor/final/PCB_final_on_rapor.pdf
git commit -m "rapor: giris, demo, sinirliliklar, sonuc, sorular, ozet ve ekler" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 11: Son denetim ve belgeleme

**Files:**
- Modify: `CLAUDE.md` (dosya tablosu, Yapılacaklar, Çalıştırma sırası), gerekirse bölüm dosyaları

- [ ] **Step 1: Baştan sona derleme zinciri**

```bash
.venv/bin/python -m rapor.sekiller
typst compile --root . rapor/final/main.typ rapor/final/PCB_final_on_rapor.pdf
.venv/bin/python -m rapor.kontrol rapor/final/PCB_final_on_rapor.pdf
.venv/bin/python -m pytest -q
git status --short
```
Expected: kontrol 18/18, tüm testler geçer; `sekiller.py` yeniden çalışınca şekil/JSON değişmemeli (demo ekranlarındaki ms değerleri dışında). `git status`'ta demo PNG'leri dışında değişiklik varsa nedenini bul.

- [ ] **Step 2: Sayfa sayfa gözle denetim** — `swift rapor/sayfalar.swift ...` ve her sayfayı Read ile aç. Kontrol listesi: kapak; içindekiler; sayfa sayısı ~15 + ekler; her şekil ve tablo numaralı ve metinde atıf yapılmış (`@fig-...`, `@tab-...`); taşan tablo/kesik metin yok; Türkçe karakterler doğru; "ön ölçüm" işareti hız geçen her tabloda/şekilde; † ‡ § açıklamaları tabloların altında; kaynakçada yalnızca atıf yapılan kaynaklar, "??" ya da bozuk kayıt yok; "henüz yazılmadı" iskelet metni kalmamış (`grep -rn "henüz yazılmadı" rapor/final/bolumler` boş).

- [ ] **Step 3: CLAUDE.md** — dosya tablosuna `rapor/sekiller.py`, `rapor/kontrol.py`, `rapor/final/` satırları; Yapılacaklar'daki "Rapor ve sunum" maddesini "final ön rapor hazır (`rapor/final/PCB_final_on_rapor.pdf`), hocanın dönüşü bekleniyor; sunum yapılacak" diye güncelle; "Çalıştırma sırası"na rapor üretimi:

```bash
# 5) Final rapor (kesin hız ölçümünden sonra da aynı sıra)
.venv/bin/python analiz.py --dir cikti cikti_s43 cikti_s44 --data veri --haric 44000020
.venv/bin/python -m rapor.sekiller
typst compile --root . rapor/final/main.typ rapor/final/PCB_final_on_rapor.pdf
.venv/bin/python -m rapor.kontrol rapor/final/PCB_final_on_rapor.pdf
```

- [ ] **Step 4: Commit**

```bash
git add CLAUDE.md rapor/final
git commit -m "Final on rapor: son denetim ve belgeleme" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
