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
