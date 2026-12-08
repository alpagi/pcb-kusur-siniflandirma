import numpy as np
import pytest

from analiz import Tahminler
from rapor.sekiller import (anlamli_ciftler, egitim_gecmisi, egitim_ozeti, kayip_tabani, kume_sayilari, model_karisiklik, ort_std, sayilar_uret,
                            sinif_recall, toplam_karisiklik, tr_sayi)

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


def test_ornek_sec_sabit_ve_haric(tmp_path):
    from rapor.sekiller import ornek_sec
    for ad in ["11_01", "12_01", "13_01", "14_01", "15_01", "44000020_01"]:
        (tmp_path / "a").mkdir(exist_ok=True)
        (tmp_path / "a" / f"{ad}.png").write_bytes(b"")
    s1 = ornek_sec(tmp_path, ["a"], n=3)
    s2 = ornek_sec(tmp_path, ["a"], n=3)
    assert s1 == s2 and len(s1["a"]) == 3
    assert all("44000020" not in p.name for p in s1["a"])


def test_binlik():
    from rapor.sekiller import binlik
    assert binlik(2761) == "2.761"
    assert binlik(18840) == "18.840"
    assert binlik(5) == "5"


def test_mcnemar_matrisi_alt_ucgen():
    from rapor.sekiller import mcnemar_matrisi
    satirlar = [{"model_a": "X", "model_b": "Y", "p_holm_s44": "0.014"},
                {"model_a": "X", "model_b": "Z", "p_holm_s44": "1.0"},
                {"model_a": "Y", "model_b": "Z", "p_holm_s44": "0.5"}]
    p = mcnemar_matrisi(satirlar, ["X", "Y", "Z"], "s44")
    assert p[1, 0] == 0.014 and p[2, 0] == 1.0 and p[2, 1] == 0.5
    assert np.isnan(p[0, 1]) and np.isnan(p[0, 0])          # ust ucgen ve kosegen bos


def test_gradcam_ornekleri_sabit(tmp_path):
    from rapor.sekiller import gradcam_ornekleri
    for s in SINIF:
        (tmp_path / s).mkdir()
        for i in range(5):
            (tmp_path / s / f"1{i}_01.png").write_bytes(b"")
    s1 = gradcam_ornekleri(tmp_path, SINIF, per_class=2)
    assert s1 == gradcam_ornekleri(tmp_path, SINIF, per_class=2)
    assert [c for _, c in s1] == ["a", "a", "b", "b"]


def test_model_karisiklik_toplamla_tutarli():
    t = Tahminler(["1", "2", "3"], ["a", "b", "b"], {"M1": ["a", "b", "a"], "M2": ["b", "b", "b"]})
    m = model_karisiklik(t, SINIF)
    assert list(m) == ["M1", "M2"]
    assert m["M1"].tolist() == [[1, 0], [1, 1]] and m["M2"].tolist() == [[0, 1], [0, 2]]
    assert (sum(m.values()) == toplam_karisiklik(t, SINIF)).all()


def test_model_karisiklik_gercek_veri():
    """Ek B'deki model basina matrisler: her biri 3.140 test kesimi, toplamlari Sekil'deki 215 hata."""
    from pathlib import Path
    from analiz import tahminleri_oku
    kok = Path(__file__).resolve().parents[1]
    yol = kok / "cikti" / "tahminler.csv"
    if not yol.exists():
        pytest.skip("cikti/tahminler.csv yok")
    siniflar = (kok / "cikti" / "classes.txt").read_text(encoding="utf-8").splitlines()
    t = tahminleri_oku(yol)
    m = model_karisiklik(t, siniflar)
    assert len(m) == 6 and all(int(v.sum()) == 3140 for v in m.values())
    toplam = toplam_karisiklik(t, siniflar)
    assert (sum(m.values()) == toplam).all()
    assert int(toplam.sum() - np.trace(toplam)) == 215


def test_yanlis_tahminler_gruplar():
    from rapor.sekiller import _yanlis_tahminler
    modeller = ["MobileNetV1", "ShuffleNetV2"]
    h = {"gercek": "short", "MobileNetV1_tahmin": "copper", "ShuffleNetV2_tahmin": "copper"}
    assert _yanlis_tahminler(h, modeller) == ["hepsi: copper"]
    h = {"gercek": "short", "MobileNetV1_tahmin": "open", "ShuffleNetV2_tahmin": "short"}
    assert _yanlis_tahminler(h, modeller) == ["open: V1"]


def test_demo_sayilari_bicim():
    from types import SimpleNamespace as NS
    from rapor.sekiller import demo_sayilari
    kart = NS(ad="12100157", kusurlar=[NS(gercek="short"), NS(gercek="open")])
    sonuclar = {"Hizli": NS(tahminler=["copper", "open"], ms_toplam=3.24),
                "Yavas": NS(tahminler=["short", "open"], ms_toplam=20.0)}
    d = demo_sayilari(kart, sonuclar, "Hizli")
    assert d["kesim"] == 2 and d["secili"] == "Hizli" and d["kart"] == "12100157"
    assert d["modeller"]["Hizli"] == {"dogru": 1, "toplam_ms": "3,2", "kesim_ms": "1,6"}
    assert d["modeller"]["Yavas"] == {"dogru": 2, "toplam_ms": "20,0", "kesim_ms": "10,0"}


def test_kayip_tabani_etiket_yumusatma():
    # 6 sinif, eps 0,1: dogru sinif 0,9167, digerleri 0,0167 -> entropi ~0,421
    assert kayip_tabani() == pytest.approx(0.42095, abs=1e-4)
    assert kayip_tabani(eps=0.0) == pytest.approx(0.0, abs=1e-12)


def test_egitim_gecmisi_seed_ortalamasi_ve_en_iyi_epoch():
    def r(kayip, val):
        return {"M": {"history": [{"epoch": i + 1, "loss": k, "val_acc": v}
                                  for i, (k, v) in enumerate(zip(kayip, val))]}}
    g = egitim_gecmisi([r([2.0, 1.0, 0.5], [80, 99, 98]), r([1.0, 0.6, 0.5], [90, 97, 99])])
    ort, std = g["M"]["kayip"]
    assert ort.tolist() == pytest.approx([1.5, 0.8, 0.5])
    assert std[-1] == pytest.approx(0.0)
    assert g["M"]["en_iyi"] == [2, 3]
    oz = egitim_ozeti(g)
    assert oz["epoch"] == 3 and oz["son_kayip_min"] == "0,50"
    assert (oz["en_iyi_min"], oz["en_iyi_max"]) == (2, 3)
    assert oz["ilk_val_min"] == "85,0"
