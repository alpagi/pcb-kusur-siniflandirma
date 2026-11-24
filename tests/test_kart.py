import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from evaluate import on_isle
from kart import Kart, Kusur, Sonuc, kart_listesi, kart_sonucu, kart_yukle, skor

KOK = Path(__file__).resolve().parent.parent
PCB = KOK / "DeepPCB" / "PCBData"
VERI = KOK / "veri"
CIKTI = KOK / "cikti"
gercek_veri = pytest.mark.skipif(not (PCB.exists() and VERI.exists()), reason="DeepPCB/ ya da veri/ yok")


def sahte_kart():
    x = np.zeros((1, 3, 224, 224), np.float32)
    return Kart("00000001", Path("t.jpg"), Path("s.jpg"),
                [Kusur((10, 10, 40, 40), "open", "test/open/00000001_00.png", x),
                 Kusur((100, 100, 140, 150), "short", "test/short/00000001_01.png", x)])


def test_skor():
    kart = sahte_kart()
    assert skor(kart, Sonuc(["open", "short"], [0.9, 0.8], 1.0)) == (2, 2)
    assert skor(kart, Sonuc(["open", "open"], [0.9, 0.8], 1.0)) == (1, 2)


def test_kart_sonucu_sahte_model():
    kart = sahte_kart()
    siniflar = ["open", "short"]
    sonuc = kart_sonucu(lambda x: np.array([0.3, 0.7]), kart, siniflar)
    assert sonuc.tahminler == ["short", "short"]
    assert sonuc.olasiliklar == pytest.approx([0.7, 0.7])
    assert sonuc.ms_toplam >= 0


@gercek_veri
def test_kart_listesi_haric():
    tum = kart_listesi(PCB, haric=())
    hepsi_haric = kart_listesi(PCB)
    assert len(tum) == 500
    assert len(hepsi_haric) == 499
    assert "44000020" not in [Path(img).stem for img, _ in hepsi_haric]


@gercek_veri
@pytest.mark.parametrize("sira", [0, 137, 498])
def test_kesimler_veri_ile_birebir_ayni(sira):
    img, ann = kart_listesi(PCB)[sira]
    kart = kart_yukle(PCB, img, ann)
    assert kart.kusurlar, "kartta kusur yok"
    assert kart.test_yolu.exists() and kart.sablon_yolu.exists()
    for k in kart.kusurlar:
        assert k.dosya.split("/")[1] == k.gercek
        beklenen = on_isle(Image.open(VERI / k.dosya))
        assert np.array_equal(k.girdi, beklenen), k.dosya


@gercek_veri
@pytest.mark.skipif(not (CIKTI / "ShuffleNetV2.onnx").exists() or not (CIKTI / "tahminler.csv").exists(),
                    reason="seed 42 modeli ya da tahminler.csv yok")
def test_tahminler_csv_ile_ayni():
    import onnxruntime as ort
    siniflar = (CIKTI / "classes.txt").read_text().split()
    sess = ort.InferenceSession(str(CIKTI / "ShuffleNetV2.onnx"), providers=["CPUExecutionProvider"])

    def calistir(x):
        z = sess.run(None, {"input": x})[0][0].astype(np.float64)
        e = np.exp(z - z.max())
        return e / e.sum()

    with open(CIKTI / "tahminler.csv", newline="") as f:
        beklenen = {s["dosya"]: s["tahmin"] for s in csv.DictReader(f) if s["model"] == "ShuffleNetV2"}
    for img, ann in kart_listesi(PCB)[:3]:
        kart = kart_yukle(PCB, img, ann)
        sonuc = kart_sonucu(calistir, kart, siniflar)
        assert sonuc.tahminler == [beklenen[k.dosya] for k in kart.kusurlar]


def resimli_sahte_kart(tmp_path):
    t, s = tmp_path / "k_test.jpg", tmp_path / "k_temp.jpg"
    Image.new("L", (640, 640), 255).save(t)
    Image.new("L", (640, 640), 200).save(s)
    k = sahte_kart()
    return Kart(k.ad, t, s, k.kusurlar)


def test_cizimler_boyut(tmp_path):
    from kart import ciz_alti_model, ciz_kucuk_kart, ciz_sablon
    kart = resimli_sahte_kart(tmp_path)
    sonuc = Sonuc(["open", "copper"], [0.9, 0.6], 3.2)
    for tuval in (ciz_sablon(kart, sonuc, "ShuffleNetV2", 1, 499),
                  ciz_alti_model(kart, {f"M{i}": sonuc for i in range(6)}, 1, 499)):
        assert tuval.shape == (720, 1280, 3) and tuval.dtype == np.uint8
    kucuk = ciz_kucuk_kart(kart, kart.kusurlar[1].dosya, 320)
    assert kucuk.shape == (320, 320, 3)
    assert (kucuk != 255).any()                         # kutular cizildi


@gercek_veri
@pytest.mark.skipif(not (CIKTI / "ShuffleNetV2.onnx").exists(), reason="seed 42 modelleri yok")
def test_demo_ana_ekran_ve_kart_baglami():
    import json
    import cv2
    from demo import FolderSource, KartBaglami, Model, draw
    results = json.loads((CIKTI / "results.json").read_text())
    classes = (CIKTI / "classes.txt").read_text().split()
    models = [Model(n, CIKTI / f"{n}.onnx", results[n], 2) for n in ("ShuffleNetV2", "MobileNetV4-Conv-S")]
    src = FolderSource(VERI / "test", hold=99, haric=["44000020"])
    assert not any("44000020" in f.name for f in src.files)
    baglam = KartBaglami(PCB, models, classes)
    kart, kusur = baglam.bul(src.current)
    assert kart is not None and kusur is not None
    assert kusur.dosya == f"test/{src.current.parent.name}/{src.current.name}"
    ok, frame, true = src.read()
    from demo import center_square, preprocess
    sq = center_square(frame)
    probs = models[0].run(preprocess(sq))
    assert draw(sq, models, 0, probs, classes, 30.0, true, kart, kusur).shape == (720, 1280, 3)
    assert draw(sq, models, 0, probs, classes, 30.0).shape == (720, 1280, 3)   # kamera: kart yok
    assert baglam.ciz("sablon", 0).shape == (720, 1280, 3)
    assert baglam.ciz("alti", 1).shape == (720, 1280, 3)
    src.next(-1)
    assert src.i == len(src.files) - 1                  # p: basa sarar
    assert baglam.bul(Path("x/test/open/99999999_00.png")) == (None, None)
