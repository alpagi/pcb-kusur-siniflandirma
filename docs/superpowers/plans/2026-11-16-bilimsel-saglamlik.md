# Bilimsel Sağlamlık (Alt Proje 1) Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Her test görüntüsü için ONNX tahminlerini kaydeden `evaluate.py`; 3 seed üzerinden ortalama ± sapma, McNemar testi ve hata galerisi üreten `analiz.py`; hatalı örneklerin Grad-CAM'i.

**Architecture:** Saf istatistik fonksiyonları `istatistik.py`'de (test edilebilir, I/O yok). `evaluate.py` ONNX çıkarımı yapıp `<cikti>/tahminler.csv` yazar; `analiz.py` bu CSV'lerden tablo ve görselleri üretir. `gradcam.py`'ye `--files` ve `--out` eklenir. Kaggle not defterine iki ek seed hücresi eklenir.

**Tech Stack:** Python 3.12 (`.venv`), onnxruntime 1.32, Pillow, numpy, scikit-learn, matplotlib, pytest. pandas yok, eklenmeyecek.

**Tasarım belgesi:** `docs/superpowers/specs/2026-11-16-bilimsel-saglamlik-design.md`

## Global Constraints

- Dal: `ek-ozellikler`. `main`'e birleştirme ve etiket yalnızca kullanıcı onayıyla.
- Eğitim koşulları `v1-temel` ile aynı; yalnızca seed değişir (43, 44).
- Test sonuçlarına bakılarak hiçbir ayar değiştirilmez.
- Ön işleme `train.py`'deki `test_transform` ile birebir aynı (RGB, 224, /255, ImageNet mean/std, CHW, fp32).
- Doğruluk toleransı: `evaluate.py` doğruluğu `results.json`'dan en çok 0,1 puan farklı olabilir; fazlası uyarı + çıkış kodu 1.
- Eksik model / sınıf uyuşmazlığı: betik durur, nedenini yazar. Sessiz atlama yok.
- Kod içi metinler ve çıktılar ASCII Türkçe (mevcut betiklerin üslubu: `dogruluk`, `goruntu`).
- Komutlar proje kökünden `.venv/bin/python ...` ile çalıştırılır.
- Commit mesajları şu satırla biter: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`

## Dosya yapısı

| Dosya | Sorumluluk |
|---|---|
| `istatistik.py` (yeni) | `metrikler`, `ort_std`, `mcnemar_kesin`, `holm`. Saf fonksiyonlar. |
| `evaluate.py` (yeni) | `on_isle`, `goruntu_listesi`, `degerlendir`, `klasoru_degerlendir`, `main`. |
| `analiz.py` (yeni) | `Tahminler`, `tahminleri_oku`, `ana_tablo`, `mcnemar_tablosu`, `hatalar`, `csv_yaz`, `markdown_tablo`, `mcnemar_isi_haritasi`, `hata_galerisi`, `main`. |
| `gradcam.py` (değişir) | `--files`, `--out` seçenekleri. |
| `kaggle/pcb_egitim.ipynb` (değişir) | Seed 43/44 hücreleri ve `.pt`'siz zip hücresi. |
| `pytest.ini`, `tests/test_istatistik.py`, `tests/test_evaluate.py`, `tests/test_analiz.py` (yeni) | Testler. |
| `CLAUDE.md` (değişir) | Dosya tablosu, yapılacaklar, sonuçlar. |

---

### Task 1: pytest kurulumu ve `istatistik.py`

**Files:**
- Create: `pytest.ini`, `istatistik.py`, `tests/test_istatistik.py`

**Interfaces:**
- Produces:
  - `metrikler(gercek: list[str], tahmin: list[str]) -> dict` anahtarlar `accuracy, precision, recall, f1` (yüzde, float)
  - `ort_std(degerler: list[float]) -> tuple[float, float]` (n<2 ise std = `math.nan`)
  - `mcnemar_kesin(b: int, c: int) -> float`
  - `holm(pler: list[float]) -> list[float]` (girdiyle aynı sırada)

- [ ] **Step 1: pytest'i kur ve yapılandır**

```bash
uv pip install --python .venv pytest
```

`pytest.ini`:
```ini
[pytest]
pythonpath = .
testpaths = tests
```

- [ ] **Step 2: Başarısız testleri yaz** — `tests/test_istatistik.py`

```python
import math

import pytest

from istatistik import holm, mcnemar_kesin, metrikler, ort_std


def test_metrikler_elle_hesaplanan():
    m = metrikler(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert m["accuracy"] == pytest.approx(75.0)
    assert m["precision"] == pytest.approx(100 * (1 + 2 / 3) / 2)
    assert m["recall"] == pytest.approx(75.0)
    assert m["f1"] == pytest.approx(100 * (2 / 3 + 0.8) / 2)


def test_ort_std():
    assert ort_std([98.0, 99.0, 100.0]) == pytest.approx((99.0, 1.0))
    ort, std = ort_std([98.5])
    assert ort == 98.5 and math.isnan(std)


@pytest.mark.parametrize("b,c,p", [(0, 0, 1.0), (0, 6, 0.03125), (6, 0, 0.03125),
                                   (5, 5, 1.0), (1, 9, 2 * 11 / 1024)])
def test_mcnemar_kesin(b, c, p):
    assert mcnemar_kesin(b, c) == pytest.approx(p)


def test_holm():
    assert holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert holm([0.6, 0.9]) == pytest.approx([1.0, 1.0])
```

- [ ] **Step 3: Testlerin başarısız olduğunu gör**

Run: `.venv/bin/python -m pytest tests/test_istatistik.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'istatistik'`

- [ ] **Step 4: `istatistik.py`'yi yaz**

```python
"""Istatistik yardimcilari: metrikler, ortalama/sapma, kesin McNemar testi, Holm duzeltmesi."""
import math
from math import comb

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def metrikler(gercek, tahmin):
    """Yuzde olarak accuracy ve macro precision/recall/F1 (train.py ile ayni tanim)."""
    p, r, f, _ = precision_recall_fscore_support(gercek, tahmin, average="macro", zero_division=0)
    return {"accuracy": 100 * accuracy_score(gercek, tahmin),
            "precision": 100 * p, "recall": 100 * r, "f1": 100 * f}


def ort_std(degerler):
    """Ortalama ve orneklem standart sapmasi (n-1). Tek deger varsa sapma nan."""
    a = np.asarray(degerler, dtype=float)
    return float(a.mean()), (float(a.std(ddof=1)) if len(a) > 1 else math.nan)


def mcnemar_kesin(b, c):
    """Kesin (binom) McNemar testi, iki yonlu.
    b: A dogru / B yanlis, c: A yanlis / B dogru.  p = min(1, 2 * P(X <= min(b, c))), X ~ Binom(b+c, 0.5)
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(pler):
    """Holm-Bonferroni duzeltmesi. Duzeltilmis p-degerlerini girdiyle ayni sirada dondurur."""
    m = len(pler)
    sira = sorted(range(m), key=lambda i: pler[i])
    duz, onceki = [0.0] * m, 0.0
    for adim, i in enumerate(sira):
        onceki = max(onceki, min(1.0, (m - adim) * pler[i]))
        duz[i] = onceki
    return duz
```

- [ ] **Step 5: Testlerin geçtiğini gör**

Run: `.venv/bin/python -m pytest tests/test_istatistik.py -q`
Expected: `8 passed`

- [ ] **Step 6: Commit**

```bash
git add pytest.ini istatistik.py tests/test_istatistik.py
git commit -m "istatistik.py: metrikler, kesin McNemar, Holm (testli)"
```

---

### Task 2: `evaluate.py`

**Files:**
- Create: `evaluate.py`, `tests/test_evaluate.py`
- Output (commit edilir): `cikti/tahminler.csv`

**Interfaces:**
- Consumes: yok (yalnızca `onnxruntime`, `Pillow`, `numpy`)
- Produces:
  - `on_isle(img: PIL.Image.Image) -> np.ndarray` şekil `(1, 3, 224, 224)`, float32
  - `goruntu_listesi(veri: str|Path, siniflar: list[str], kume: str = "test") -> list[tuple[str, str]]` — `(veri'ye göreli posix yol, gerçek sınıf)`, sınıf sırası `siniflar`, dosya adına göre sıralı
  - `degerlendir(model_yolu, dosyalar, veri, donusum=None) -> list[tuple[int, float]]` — `(tahmin indeksi, olasılık)`
  - `klasoru_degerlendir(d, veri) -> bool` — `<d>/tahminler.csv` yazar; tüm modeller toleranstaysa True
  - CSV sütunları: `dosya, gercek, model, tahmin, olasilik`; model sırası `results.json` anahtar sırası

- [ ] **Step 1: Başarısız testleri yaz** — `tests/test_evaluate.py`

```python
import csv
import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from evaluate import degerlendir, goruntu_listesi, klasoru_degerlendir, on_isle


def kucuk_model(yol):
    """Kirmizi kanal ortalamasi yuksekse sinif 0, dusukse sinif 1 diyen kucuk ONNX modeli."""
    W = numpy_helper.from_array(np.array([[1, -1], [0, 0], [0, 0]], dtype=np.float32), "W")
    graf = helper.make_graph(
        [helper.make_node("GlobalAveragePool", ["input"], ["g"]),
         helper.make_node("Flatten", ["g"], ["f"]),
         helper.make_node("MatMul", ["f", "W"], ["logits"])],
        "kucuk",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])],
        [W])
    m = helper.make_model(graf, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 10
    onnx.save(m, str(yol))


def renkli_veri(kok):
    """veri/test/kirmizi/a.png ve veri/test/mavi/a.png"""
    for ad, renk in [("kirmizi", (255, 0, 0)), ("mavi", (0, 0, 255))]:
        (kok / "test" / ad).mkdir(parents=True)
        Image.new("RGB", (224, 224), renk).save(kok / "test" / ad / "a.png")


def test_on_isle_sekil_ve_deger():
    x = on_isle(Image.new("RGB", (224, 224), (255, 255, 255)))
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    assert np.allclose(x[0, :, 0, 0], (1 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225]))


def test_on_isle_train_ile_ayni():
    from train import test_transform
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8))
    assert np.allclose(on_isle(img), test_transform()(img).unsqueeze(0).numpy(), atol=1e-6)


def test_goruntu_listesi(tmp_path):
    renkli_veri(tmp_path)
    assert goruntu_listesi(tmp_path, ["mavi", "kirmizi"]) == [
        ("test/mavi/a.png", "mavi"), ("test/kirmizi/a.png", "kirmizi")]


def test_goruntu_listesi_sinif_uyusmazligi(tmp_path):
    renkli_veri(tmp_path)
    import pytest
    with pytest.raises(SystemExit):
        goruntu_listesi(tmp_path, ["kirmizi"])


def test_degerlendir_kucuk_model(tmp_path):
    kucuk_model(tmp_path / "m.onnx")
    renkli_veri(tmp_path / "veri")
    dosyalar = goruntu_listesi(tmp_path / "veri", ["kirmizi", "mavi"])
    sonuc = degerlendir(tmp_path / "m.onnx", dosyalar, tmp_path / "veri")
    assert [k for k, _ in sonuc] == [0, 1]
    assert all(0.5 < p <= 1.0 for _, p in sonuc)


def test_klasoru_degerlendir(tmp_path):
    d = tmp_path / "cikti"
    d.mkdir()
    kucuk_model(d / "Kucuk.onnx")
    (d / "classes.txt").write_text("kirmizi\nmavi")
    (d / "results.json").write_text(json.dumps({"Kucuk": {"accuracy": 100.0}}))
    renkli_veri(tmp_path / "veri")
    assert klasoru_degerlendir(d, tmp_path / "veri") is True
    with open(d / "tahminler.csv", newline="") as f:
        satirlar = list(csv.DictReader(f))
    assert [(s["dosya"], s["gercek"], s["model"], s["tahmin"]) for s in satirlar] == [
        ("test/kirmizi/a.png", "kirmizi", "Kucuk", "kirmizi"),
        ("test/mavi/a.png", "mavi", "Kucuk", "mavi")]


def test_klasoru_degerlendir_fark_buyuk(tmp_path):
    d = tmp_path / "cikti"
    d.mkdir()
    kucuk_model(d / "Kucuk.onnx")
    (d / "classes.txt").write_text("kirmizi\nmavi")
    (d / "results.json").write_text(json.dumps({"Kucuk": {"accuracy": 50.0}}))
    renkli_veri(tmp_path / "veri")
    assert klasoru_degerlendir(d, tmp_path / "veri") is False
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/bin/python -m pytest tests/test_evaluate.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'evaluate'`

- [ ] **Step 3: `evaluate.py`'yi yaz**

```python
"""
PCB kusur siniflandirma - DEGERLENDIRME (her goruntu icin tahmin)

Bir ya da daha fazla cikti klasorundeki her ONNX modelini test kumesinin tum
goruntulerinde calistirir ve her goruntunun tahminini kaydeder. Genisletilmis
analizlerin (analiz.py) tek veri kaynagi budur.

  python evaluate.py --dir cikti cikti_s43 cikti_s44 --data veri

Cikti: <dir>/tahminler.csv  (dosya, gercek, model, tahmin, olasilik)
On isleme train.py'deki test_transform ile birebir aynidir (fp32, CPU).
Kaggle testi GPU'da fp16 (AMP) ile yapildigi icin birkac sinirdaki ornek
degisebilir; dogruluk results.json'dan 0,1 puandan fazla farkliysa uyarir.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG = 224
TOLERANS = 0.1  # puan


def on_isle(img):
    """PIL goruntusu -> 1x3x224x224 float32 (train.test_transform ile ayni)."""
    img = img.convert("RGB")
    if img.size != (IMG, IMG):
        img = img.resize((IMG, IMG), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def goruntu_listesi(veri, siniflar, kume="test"):
    """[(veri'ye goreli yol, gercek sinif), ...]; sinif sirasi `siniflar`, dosyalar ada gore sirali."""
    veri = Path(veri)
    kok = veri / kume
    klasorler = sorted(p.name for p in kok.iterdir() if p.is_dir())
    if klasorler != sorted(siniflar):
        raise SystemExit(f"HATA: {kok} siniflari {klasorler}, classes.txt {sorted(siniflar)} ile uyusmuyor")
    return [(f.relative_to(veri).as_posix(), c)
            for c in siniflar for f in sorted((kok / c).glob("*.png"))]


def degerlendir(model_yolu, dosyalar, veri, donusum=None):
    """Her dosya icin (tahmin indeksi, olasilik). donusum: PIL -> PIL (ileride bozulmalar icin)."""
    sess = ort.InferenceSession(str(model_yolu), providers=["CPUExecutionProvider"])
    ad = sess.get_inputs()[0].name
    sonuc = []
    for rel, _ in dosyalar:
        img = Image.open(Path(veri) / rel)
        if donusum is not None:
            img = donusum(img)
        z = sess.run(None, {ad: on_isle(img)})[0][0].astype(np.float64)
        e = np.exp(z - z.max())
        p = e / e.sum()
        k = int(p.argmax())
        sonuc.append((k, float(p[k])))
    return sonuc


def klasoru_degerlendir(d, veri):
    """Bir cikti klasorunu degerlendirir ve <d>/tahminler.csv yazar.
    Doner: tum modellerin dogrulugu results.json'a TOLERANS icinde mi."""
    d = Path(d)
    siniflar = (d / "classes.txt").read_text().split()
    results = json.loads((d / "results.json").read_text())
    dosyalar = goruntu_listesi(veri, siniflar)
    satirlar, tamam = [], True
    for model in results:
        yol = d / f"{model}.onnx"
        if not yol.exists():
            raise SystemExit(f"HATA: {yol} yok. Bu model degerlendirilemez.")
        tahmin = degerlendir(yol, dosyalar, veri)
        dogru = sum(siniflar[k] == g for (k, _), (_, g) in zip(tahmin, dosyalar))
        acc = 100 * dogru / len(dosyalar)
        hedef = results[model]["accuracy"]
        uygun = abs(acc - hedef) <= TOLERANS
        tamam = tamam and uygun
        print(f"  {model:20s} dogruluk %{acc:.2f}  (results.json %{hedef:.2f}, fark {acc - hedef:+.2f})"
              f"  {'tamam' if uygun else '!!! FARK BUYUK'}")
        satirlar += [{"dosya": rel, "gercek": g, "model": model, "tahmin": siniflar[k], "olasilik": f"{p:.6f}"}
                     for (rel, g), (k, p) in zip(dosyalar, tahmin)]
    with open(d / "tahminler.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dosya", "gercek", "model", "tahmin", "olasilik"])
        w.writeheader()
        w.writerows(satirlar)
    print(f"  -> {d / 'tahminler.csv'} ({len(satirlar)} satir)")
    return tamam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", nargs="+", default=["cikti"], help="cikti klasor(ler)i")
    ap.add_argument("--data", default="veri")
    args = ap.parse_args()
    tamam = True
    for d in args.dir:
        print(f"== {d} ==")
        tamam = klasoru_degerlendir(d, args.data) and tamam
    if not tamam:
        print("\n!!! En az bir modelde dogruluk results.json'dan 0,1 puandan fazla farkli. Inceleyin.")
        sys.exit(1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/bin/python -m pytest tests/test_evaluate.py -q`
Expected: `7 passed`

- [ ] **Step 5: Gerçek seed 42 modelleriyle çalıştır**

Run: `.venv/bin/python evaluate.py --dir cikti --data veri`
Expected: 6 satır `tamam`, çıkış kodu 0, `cikti/tahminler.csv` 18.840 veri satırı (3140 × 6).
Bir model `!!! FARK BUYUK` derse: dur, farkı ve hangi görüntülerin değiştiğini kullanıcıya bildir (tolerans değiştirme).

- [ ] **Step 6: Commit**

```bash
git add evaluate.py tests/test_evaluate.py cikti/tahminler.csv
git commit -m "evaluate.py: her test goruntusu icin ONNX tahmini (seed 42 dogrulandi)"
```

---

### Task 3: `analiz.py`

**Files:**
- Create: `analiz.py`, `tests/test_analiz.py`
- Output (commit edilir): `analiz/` (seed 42 ile ilk çıktı)

**Interfaces:**
- Consumes: `istatistik.metrikler`, `istatistik.ort_std`, `istatistik.mcnemar_kesin`, `istatistik.holm` (Task 1); `<dir>/tahminler.csv` biçimi (Task 2)
- Produces:
  - `Tahminler(dosyalar: list[str], gercek: list[str], modeller: dict[str, list[str]])`
  - `tahminleri_oku(yol) -> Tahminler`
  - `ana_tablo(seedler: dict[int, Tahminler], results: dict, bench: dict|None) -> list[dict]`
  - `mcnemar_tablosu(seedler: dict[int, Tahminler]) -> list[dict]` anahtarlar: `model_a, model_b, b_s<seed>, c_s<seed>, p_s<seed>, p_holm_s<seed>, anlamli_seed_sayisi`
  - `hatalar(t: Tahminler) -> list[dict]` anahtarlar: `dosya, gercek, yanilan_sayisi, <model>_tahmin`
  - Dosyalar: `analiz/ana_tablo.csv`, `analiz/mcnemar.csv`, `analiz/mcnemar.png`, `analiz/hatalar_s<seed>.csv`, `analiz/hata_galerisi.png`, `analiz/en_zor_8.txt`

- [ ] **Step 1: Başarısız testleri yaz** — `tests/test_analiz.py`

```python
import csv

import pytest

from analiz import Tahminler, ana_tablo, hatalar, mcnemar_tablosu, tahminleri_oku


def csv_yaz_test(yol, satirlar):
    with open(yol, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dosya", "gercek", "model", "tahmin", "olasilik"])
        w.writeheader()
        w.writerows(satirlar)


def test_tahminleri_oku(tmp_path):
    yol = tmp_path / "tahminler.csv"
    csv_yaz_test(yol, [
        {"dosya": "test/b/2.png", "gercek": "b", "model": "M1", "tahmin": "b", "olasilik": "0.9"},
        {"dosya": "test/a/1.png", "gercek": "a", "model": "M1", "tahmin": "b", "olasilik": "0.6"},
        {"dosya": "test/b/2.png", "gercek": "b", "model": "M2", "tahmin": "a", "olasilik": "0.7"},
        {"dosya": "test/a/1.png", "gercek": "a", "model": "M2", "tahmin": "a", "olasilik": "0.8"},
    ])
    t = tahminleri_oku(yol)
    assert t.dosyalar == ["test/a/1.png", "test/b/2.png"]
    assert t.gercek == ["a", "b"]
    assert t.modeller == {"M1": ["b", "b"], "M2": ["a", "a"]}


def test_tahminleri_oku_eksik_satir(tmp_path):
    yol = tmp_path / "tahminler.csv"
    csv_yaz_test(yol, [
        {"dosya": "test/a/1.png", "gercek": "a", "model": "M1", "tahmin": "a", "olasilik": "1"},
        {"dosya": "test/b/2.png", "gercek": "b", "model": "M1", "tahmin": "b", "olasilik": "1"},
        {"dosya": "test/a/1.png", "gercek": "a", "model": "M2", "tahmin": "a", "olasilik": "1"},
    ])
    with pytest.raises(SystemExit):
        tahminleri_oku(yol)


GERCEK = ["a"] * 10


def test_ana_tablo_iki_seed():
    seedler = {
        42: Tahminler([str(i) for i in range(10)], GERCEK, {"M": ["a"] * 10}),       # %100
        43: Tahminler([str(i) for i in range(10)], GERCEK, {"M": ["a"] * 8 + ["b"] * 2}),  # %80
    }
    results = {"M": {"params_m": 1.0, "size_mb_onnx": 4.0}}
    satir = ana_tablo(seedler, results, None)[0]
    assert satir["model"] == "M" and satir["seed_sayisi"] == 2
    assert satir["accuracy_ort"] == pytest.approx(90.0)
    assert satir["accuracy_std"] == pytest.approx(14.14, abs=0.01)
    assert satir["params_m"] == 1.0 and satir["size_mb"] == 4.0
    assert satir["ms"] == "" and satir["fps"] == ""


def test_ana_tablo_hiz_ve_tek_seed():
    seedler = {42: Tahminler(["0"], ["a"], {"M": ["a"]})}
    results = {"M": {"params_m": 1.0, "size_mb_onnx": 4.0}}
    bench = {"modeller": {"M": {"ms_median": 2.5, "fps": 400.0}}}
    satir = ana_tablo(seedler, results, bench)[0]
    assert satir["accuracy_std"] == ""
    assert satir["ms"] == 2.5 and satir["fps"] == 400.0


def test_mcnemar_tablosu():
    dosyalar = [str(i) for i in range(10)]
    seedler = {42: Tahminler(dosyalar, GERCEK, {"A": ["a"] * 10, "B": ["a"] * 4 + ["b"] * 6})}
    satir = mcnemar_tablosu(seedler)[0]
    assert (satir["model_a"], satir["model_b"]) == ("A", "B")
    assert (satir["b_s42"], satir["c_s42"]) == (6, 0)
    assert satir["p_s42"] == pytest.approx(0.03125)
    assert satir["p_holm_s42"] == pytest.approx(0.03125)
    assert satir["anlamli_seed_sayisi"] == 1


def test_hatalar_siralama():
    t = Tahminler(["x", "y", "z"], ["a", "a", "a"],
                  {"M1": ["a", "b", "b"], "M2": ["a", "a", "b"]})
    h = hatalar(t)
    assert [(s["dosya"], s["yanilan_sayisi"]) for s in h] == [("z", 2), ("y", 1)]
    assert h[1]["M1_tahmin"] == "b" and h[1]["M2_tahmin"] == "a"
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/bin/python -m pytest tests/test_analiz.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'analiz'`

- [ ] **Step 3: `analiz.py`'yi yaz**

```python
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
    print(f"\nCiktilar: {out}/")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/bin/python -m pytest -q`
Expected: tüm testler geçer (`8 + 7 + 6 = 21 passed`)

- [ ] **Step 5: Seed 42 ile çalıştır ve çıktıları kontrol et**

Run: `.venv/bin/python analiz.py --dir cikti --data veri`
Expected:
- Markdown tabloda Acc sütunu `evaluate.py`'nin Task 2'de yazdığı doğruluklarla aynı; sapma yok (tek seed).
- `analiz/` içinde: `ana_tablo.csv`, `mcnemar.csv`, `mcnemar.png`, `hatalar_s42.csv`, `hata_galerisi.png`, `en_zor_8.txt`.
- `hata_galerisi.png` ve `mcnemar.png`'ye Read ile bak: yazılar okunur, taşma yok.

- [ ] **Step 6: Commit**

```bash
git add analiz.py tests/test_analiz.py analiz/
git commit -m "analiz.py: ana tablo, McNemar+Holm, hata galerisi (seed 42 ile ilk cikti)"
```

---

### Task 4: `gradcam.py` — `--files` ve `--out`

**Files:**
- Modify: `gradcam.py` (`main` içindeki argparse ve örnek seçimi, kaydetme satırı)
- Output (commit edilir): `analiz/gradcam_hatalar.png`

**Interfaces:**
- Consumes: `analiz/en_zor_8.txt` (Task 3)
- Produces: `python gradcam.py --dir cikti --files <yol...> --out <png>`; `--files` yoksa davranış değişmez.

- [ ] **Step 1: argparse'a seçenekleri ekle** — `gradcam.py` `main()` içinde `--seed` satırından sonra:

```python
    ap.add_argument("--files", nargs="+", help="rastgele ornek yerine bu goruntuler (gercek sinif = klasor adi)")
    ap.add_argument("--out", help="cikti dosyasi (varsayilan: <dir>/gradcam.png)")
```

- [ ] **Step 2: Örnek seçimini değiştir** — şu bloğu:

```python
    rng = random.Random(args.seed)
    samples = []                              # (dosya, gercek sinif)
    for c in classes:
        files = sorted((Path(args.data) / "test" / c).glob("*.png"))
        samples += [(f, c) for f in rng.sample(files, min(args.per_class, len(files)))]
```

şununla değiştir:

```python
    samples = []                              # (dosya, gercek sinif)
    if args.files:
        for f in map(Path, args.files):
            if f.parent.name not in classes:
                raise SystemExit(f"HATA: {f} klasor adi bir sinif degil: {f.parent.name}")
            samples.append((f, f.parent.name))
    else:
        rng = random.Random(args.seed)
        for c in classes:
            files = sorted((Path(args.data) / "test" / c).glob("*.png"))
            samples += [(f, c) for f in rng.sample(files, min(args.per_class, len(files)))]
```

- [ ] **Step 3: Kaydetme satırlarını değiştir** — şunu:

```python
    fig.savefig(d / "gradcam.png", dpi=150)
    print("Kaydedildi:", d / "gradcam.png")
```

şununla değiştir:

```python
    out_path = Path(args.out) if args.out else d / "gradcam.png"
    fig.savefig(out_path, dpi=150)
    print("Kaydedildi:", out_path)
```

- [ ] **Step 4: Hatalı örneklerle çalıştır**

Run: `.venv/bin/python gradcam.py --dir cikti --files $(cat analiz/en_zor_8.txt) --out analiz/gradcam_hatalar.png`
Expected: `Kaydedildi: analiz/gradcam_hatalar.png`. Read ile bak: 8 satır × 7 sütun; yanlış tahminler kırmızı başlıklı.

- [ ] **Step 5: Varsayılan davranışın bozulmadığını doğrula**

Run: `.venv/bin/python gradcam.py --data veri --dir cikti --per-class 1 --out <scratchpad>/gc_kontrol.png` (proje dışındaki geçici klasör)
Expected: 6 satırlık ızgara, hata yok. `cikti/gradcam.png` değişmedi (`git status` temiz).

- [ ] **Step 6: Commit**

```bash
git add gradcam.py analiz/gradcam_hatalar.png
git commit -m "gradcam.py: --files ve --out; en zor 8 hatanin Grad-CAM'i"
```

---

### Task 5: Kaggle not defterine ek seed hücreleri

**Files:**
- Modify: `kaggle/pcb_egitim.ipynb` (sona hücre ekleme)

**Interfaces:**
- Produces: Kaggle'da `cikti_s43/`, `cikti_s44/` ve indirme için `cikti_seeds.zip` (`.pt` hariç).

- [ ] **Step 1: Hücreleri ekle**

```bash
.venv/bin/python - <<'EOF'
import json
yol = "kaggle/pcb_egitim.ipynb"
nb = json.load(open(yol))
yeni = [
    ("markdown", "## 7) Ek seed'ler (bilimsel saglamlik)\nYeni oturumda once 1. ve 2. hucreleri calistir, sonra bu iki hucreyi sirayla (her biri ~25 dk). Diger tum ayarlar ayni; yalnizca seed degisir."),
    ("code", "!python train.py --data {VERI} --out cikti_s43 --seed 43"),
    ("code", "!python train.py --data {VERI} --out cikti_s44 --seed 44"),
    ("markdown", "## 8) Seed sonuclarini indir (.pt olmadan)"),
    ("code", "!rm -f cikti_seeds.zip && zip -qr cikti_seeds.zip cikti_s43 cikti_s44 -x '*.pt'\nfrom IPython.display import FileLink\nFileLink('cikti_seeds.zip')"),
]
n = len(nb["cells"])
for i, (tur, kaynak) in enumerate(yeni):
    c = {"cell_type": tur, "id": f"c{n + i}", "metadata": {}, "source": kaynak.splitlines(keepends=True)}
    if tur == "code":
        c.update(outputs=[], execution_count=None)
    nb["cells"].append(c)
open(yol, "w").write(json.dumps(nb, indent=1, ensure_ascii=False))
print(len(nb["cells"]), "hucre")
EOF
```

Expected: `18 hucre`

- [ ] **Step 2: Doğrula** — `json.load` hata vermiyor; son 5 hücre yukarıdaki içerikte.

- [ ] **Step 3: Commit ve push**

```bash
git add kaggle/pcb_egitim.ipynb
git commit -m "Kaggle not defteri: seed 43/44 hucreleri"
git push origin ek-ozellikler
```

- [ ] **Step 4: Kullanıcıya Kaggle adımlarını anlat** (kullanıcı yapar)
  1. Kaggle'da not defterini aç (eski taslak duruyorsa ona sona 5 hücreyi elle ekle ya da File → Import Notebook ile yeni sürümü yükle).
  2. GPU T4 x2 + Internet On + `pcb-veri` girdisi.
  3. 1. ve 2. hücre, sonra 7. bölümdeki iki eğitim hücresi (her biri ~25 dk), sonra 8. bölüm.
  4. `cikti_seeds.zip`'i indir, proje klasörüne aç (`cikti_s43/`, `cikti_s44/` oluşur), oturumu kapat.

---

### Task 6: 3 seed analizi, belgeler ve sürüm

**Files:**
- Output: `cikti_s43/tahminler.csv`, `cikti_s44/tahminler.csv`, `analiz/*` (güncellenir)
- Modify: `CLAUDE.md`, `.gitignore` gerekmiyor (`.onnx` zaten hariç)

**Interfaces:**
- Consumes: Task 2 `evaluate.py`, Task 3 `analiz.py`, Task 5'in Kaggle çıktıları

- [ ] **Step 1: Seed klasörlerini kontrol et**

Run: `ls cikti_s43 cikti_s44 && cat cikti_s43/kosullar.json cikti_s44/kosullar.json`
Expected: her klasörde 6 `.onnx`, `results.json`, `classes.txt`; `seed` 43 ve 44; diğer ayarlar `cikti/kosullar.json` ile aynı (`epochs 15, batch 64, lr 0.001`). Farklıysa dur ve kullanıcıya bildir.

- [ ] **Step 2: Değerlendir**

Run: `.venv/bin/python evaluate.py --dir cikti_s43 cikti_s44 --data veri`
Expected: 12 satır `tamam`, çıkış kodu 0.

- [ ] **Step 3: 3 seed analizi**

Run: `.venv/bin/python analiz.py --dir cikti cikti_s43 cikti_s44 --data veri`
Expected: tabloda `± sapma` var; McNemar özetinde 15 çift; hata galerisi seed 42 ile Task 3'tekiyle aynı.
`analiz/mcnemar.png` ve tabloya Read ile bak.

- [ ] **Step 4: CLAUDE.md'yi güncelle**
  - Dosyalar tablosuna `evaluate.py`, `analiz.py`, `istatistik.py` satırları (ne yapar / nerede / durum).
  - Çalıştırma sırasına: `evaluate.py` ve `analiz.py` komutları, test komutu `.venv/bin/python -m pytest -q`.
  - "Yapılacaklar"a alt proje 1'i tamamlandı olarak ekle; ana tabloyu (ortalama ± sapma) ve McNemar özetini (kaç çift kaç seed'de anlamlı) ve "6 modelin hepsinin yanıldığı" görüntü sayısını yaz.

- [ ] **Step 5: Commit ve push**

```bash
git add cikti_s43/tahminler.csv cikti_s44/tahminler.csv cikti_s43/*.json cikti_s44/*.json cikti_s43/classes.txt cikti_s44/classes.txt analiz/ CLAUDE.md
git commit -m "Alt proje 1: 3 seed analizi (ortalama ± sapma, McNemar, hata galerisi)"
git push origin ek-ozellikler
```

- [ ] **Step 6: Kullanıcı onayıyla `main`'e birleştir, etiketle, Release**

Kullanıcıya sor; onay gelirse:
```bash
git switch main && git merge --no-ff ek-ozellikler -m "Alt proje 1: bilimsel saglamlik"
git tag -a v2-bilimsel -m "3 seed, McNemar, hata analizi"
git push origin main v2-bilimsel
zip -qr cikti_seeds_43_44.zip cikti_s43 cikti_s44 -x "*.DS_Store"
gh release create v2-bilimsel cikti_seeds_43_44.zip --title "v2-bilimsel: seed 43/44 modelleri" --notes "Seed 43 ve 44 ONNX modelleri ve sonuclari. Seed 42 modelleri v1-temel surumunde."
git switch ek-ozellikler && git merge --ff-only main
```
