"""
PCB kusur siniflandirma - TAM KART MODU (demo.py icin)

DeepPCB test kartinin tamamini gosterir: karttaki her kusur etiket kutusundan
kesilir (prepare_deeppcb.py ile birebir ayni sekilde), secili model her kesimi
siniflandirir. Kutular DeepPCB etiketlerinden gelir; model kusuru BULMAZ,
yalnizca siniflandirir.

Bu modul demo.py'ye bagimli degildir; veri, sonuc ve cizim fonksiyonlarini icerir.
"""
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluate import on_isle
from prepare_deeppcb import CLASSES, crop_box, find_image, read_list

KESIM = {"min_side": 64, "margin": 1.6, "size": 224}  # prepare_deeppcb.py varsayilanlari
HARIC_VARSAYILAN = ("44000020",)  # uzerine elle kutu ve yazi cizilmis test karti


@dataclass
class Kusur:
    kutu: tuple          # (x1, y1, x2, y2) kart pikselinde
    gercek: str          # sinif adi
    dosya: str           # veri/'ye goreli karsilik gelen kesim, ör. test/open/00041000_03.png
    girdi: np.ndarray    # 1x3x224x224 model girdisi


@dataclass
class Kart:
    ad: str              # ör. "12000001"
    test_yolu: Path
    sablon_yolu: Path
    kusurlar: list


@dataclass
class Sonuc:
    tahminler: list      # kusurlar ile ayni sirada sinif adlari
    olasiliklar: list
    ms_toplam: float     # tum kesimler icin toplam model calisma suresi


def kart_listesi(pcb, haric=HARIC_VARSAYILAN):
    """test.txt'teki (goruntu, etiket) ciftleri, dosya sirasinda; `haric` kartlar cikarilir."""
    return [(img, ann) for img, ann in read_list(Path(pcb), "test.txt") if Path(img).stem not in haric]


def kart_yukle(pcb, rel_img, rel_ann):
    """Karti ve kusur kesimlerini prepare_deeppcb.export ile ayni kurallarla yukler."""
    pcb = Path(pcb)
    test_yolu = find_image(pcb, rel_img)
    img = Image.open(test_yolu).convert("RGB")
    stem = Path(rel_img).stem
    kusurlar = []
    for i, satir in enumerate((pcb / rel_ann).read_text().splitlines()):
        nums = [int(n) for n in re.findall(r"-?\d+", satir)]
        if len(nums) != 5 or nums[4] not in CLASSES:
            continue
        sinif = CLASSES[nums[4]]
        parca = crop_box(img, nums[:4], KESIM["min_side"], KESIM["margin"])
        parca = parca.resize((KESIM["size"], KESIM["size"]), Image.BICUBIC)
        kusurlar.append(Kusur(tuple(nums[:4]), sinif, f"test/{sinif}/{stem}_{i:02d}.png", on_isle(parca)))
    sablon = test_yolu.with_name(test_yolu.name.replace("_test", "_temp"))
    return Kart(stem, test_yolu, sablon, kusurlar)


def kart_sonucu(calistir, kart, siniflar):
    """calistir(x) -> sinif olasiliklari. Karttaki her kusuru siniflandirir."""
    tahmin, olas, ms = [], [], 0.0
    for k in kart.kusurlar:
        t = time.perf_counter()
        p = np.asarray(calistir(k.girdi))
        ms += (time.perf_counter() - t) * 1000
        j = int(p.argmax())
        tahmin.append(siniflar[j])
        olas.append(float(p[j]))
    return Sonuc(tahmin, olas, ms)


def skor(kart, sonuc):
    """(dogru sayisi, kusur sayisi)"""
    return sum(t == k.gercek for t, k in zip(sonuc.tahminler, kart.kusurlar)), len(kart.kusurlar)


# ----------------------------------------------------------------------------- cizim
W, H = 1280, 720
FONT = cv2.FONT_HERSHEY_SIMPLEX
ZEMIN = (241, 246, 247)                                   # BGR
INK, ACC, SOFT = (61, 33, 20), (31, 80, 180), (120, 110, 100)
DOGRU, YANLIS, GRI = (60, 150, 60), (40, 40, 210), (150, 150, 150)
NOT = "Kutular DeepPCB etiketlerinden; model yalnizca siniflandirir."


def _yazi(tuval, metin, xy, olcek=0.5, renk=INK, kalin=1):
    cv2.putText(tuval, metin, xy, FONT, olcek, renk, kalin, cv2.LINE_AA)


def _kart_bgr(yol, boyut):
    img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"HATA: kart goruntusu okunamadi: {yol}")
    return cv2.resize(img, (boyut, boyut), interpolation=cv2.INTER_AREA)


def _kutular(img, kart, sonuc, olcek, etiket=True, kalin=2, renk=None):
    """Kutulari ciz. renk verilirse hepsi o renkte (sablon icin); yoksa dogru/yanlis rengi."""
    for k, t in zip(kart.kusurlar, sonuc.tahminler if sonuc else [None] * len(kart.kusurlar)):
        x1, y1, x2, y2 = (int(round(v * olcek)) for v in k.kutu)
        r = renk or (DOGRU if t == k.gercek else YANLIS)
        cv2.rectangle(img, (x1, y1), (x2, y2), r, kalin)
        if not etiket or t is None:
            continue
        metin = t if t == k.gercek else f"{t} (gercek: {k.gercek})"
        (tw, th), _ = cv2.getTextSize(metin, FONT, 0.45, 1)
        ty = y1 - 4 if y1 - th - 8 > 0 else y2 + th + 6
        tx = min(max(x1, 0), img.shape[1] - tw - 4)
        cv2.rectangle(img, (tx, ty - th - 3), (tx + tw + 4, ty + 3), r, -1)
        _yazi(img, metin, (tx + 2, ty), 0.45, (255, 255, 255))


def _ozet(kart, sonuc):
    d, n = skor(kart, sonuc)
    return d, n, f"{d}/{n} dogru", f"{sonuc.ms_toplam:.1f} ms ({n} kesim, {sonuc.ms_toplam / max(n, 1):.1f} ms/kesim)"


def ciz_kart(kart, sonuc, model_adi, no, toplam):
    """Kart + panel: solda 720x720 kart, sagda kusur listesi."""
    tuval = np.full((H, W, 3), ZEMIN, np.uint8)
    img = _kart_bgr(kart.test_yolu, H)
    _kutular(img, kart, sonuc, H / 640)
    tuval[:, :H] = img
    x0 = H + 24
    d, n, skor_metni, ms_metni = _ozet(kart, sonuc)
    _yazi(tuval, model_adi, (x0, 44), 0.95, INK, 2)
    _yazi(tuval, f"Kart {kart.ad}   ({no}/{toplam})", (x0, 74), 0.5, SOFT)
    _yazi(tuval, skor_metni, (x0, 128), 1.3, DOGRU if d == n else YANLIS, 3)
    _yazi(tuval, ms_metni, (x0, 158), 0.5, SOFT)
    _yazi(tuval, "KUSURLAR  (tahmin  <-  gercek)", (x0, 200), 0.45, SOFT)
    satir = 16
    for i, (k, t, p) in enumerate(zip(kart.kusurlar, sonuc.tahminler, sonuc.olasiliklar)):
        if i == satir:
            _yazi(tuval, f"... +{n - satir} kusur daha", (x0, 228 + i * 25), 0.45, SOFT)
            break
        ok = t == k.gercek
        metin = f"#{i + 1:<2d} {t:<10s} %{p * 100:3.0f}" + ("" if ok else f"   <- {k.gercek}")
        _yazi(tuval, metin, (x0, 228 + i * 25), 0.5, DOGRU if ok else YANLIS, 1 if ok else 2)
    _yazi(tuval, "1-6 model  n/p kart  t sablon  a 6 model  k kesim modu  q cikis", (x0, H - 44), 0.42, SOFT)
    _yazi(tuval, NOT, (x0, H - 20), 0.42, SOFT)
    return tuval


def ciz_sablon(kart, sonuc, model_adi, no, toplam):
    """Solda kusurlu kart (kutulu), sagda kusursuz sablon (kutu yerleri gri)."""
    tuval = np.full((H, W, 3), ZEMIN, np.uint8)
    b, y0, xa, xb = 620, 40, 13, 647
    img = _kart_bgr(kart.test_yolu, b)
    _kutular(img, kart, sonuc, b / 640)
    tuval[y0:y0 + b, xa:xa + b] = img
    if kart.sablon_yolu.exists():
        sab = _kart_bgr(kart.sablon_yolu, b)
        _kutular(sab, kart, None, b / 640, etiket=False, kalin=1, renk=GRI)
        tuval[y0:y0 + b, xb:xb + b] = sab
    else:
        _yazi(tuval, "sablon bulunamadi", (xb + 200, y0 + b // 2), 0.7, SOFT)
    _yazi(tuval, f"Kusurlu kart {kart.ad}  ({no}/{toplam})", (xa, 28), 0.6, INK, 2)
    _yazi(tuval, "Kusursuz sablon", (xb, 28), 0.6, INK, 2)
    d, n, skor_metni, ms_metni = _ozet(kart, sonuc)
    _yazi(tuval, f"{model_adi}:  {skor_metni}   |   {ms_metni}", (xa, 690), 0.6, DOGRU if d == n else YANLIS, 2)
    _yazi(tuval, NOT, (xa, 712), 0.42, SOFT)
    return tuval


def ciz_alti_model(kart, sonuclar, no, toplam):
    """3x2 izgara: ayni kart, her hucrede bir modelin dogru/yanlis kutulari."""
    tuval = np.full((H, W, 3), ZEMIN, np.uint8)
    hw, hh, b = W // 3, H // 2, 296
    for i, (ad, sonuc) in enumerate(sonuclar.items()):
        x, y = (i % 3) * hw, (i // 3) * hh
        img = _kart_bgr(kart.test_yolu, b)
        _kutular(img, kart, sonuc, b / 640, etiket=False, kalin=2)
        tuval[y + 50:y + 50 + b, x + (hw - b) // 2:x + (hw - b) // 2 + b] = img
        d, n, skor_metni, _ = _ozet(kart, sonuc)
        _yazi(tuval, f"{i + 1} {ad}", (x + 14, y + 22), 0.6, INK, 2)
        _yazi(tuval, f"{skor_metni}   {sonuc.ms_toplam:.1f} ms", (x + 14, y + 42), 0.55,
              DOGRU if d == n else YANLIS, 2)
    _yazi(tuval, f"Kart {kart.ad} ({no}/{toplam})  |  yesil dogru, kirmizi yanlis", (14, H - 6), 0.4, SOFT)
    return tuval
