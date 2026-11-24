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
