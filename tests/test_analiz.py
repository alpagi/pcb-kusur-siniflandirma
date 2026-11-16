import csv

import pytest

from analiz import Tahminler, ana_tablo, filtrele, hatalar, mcnemar_tablosu, tahminleri_oku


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
        42: Tahminler([str(i) for i in range(10)], GERCEK, {"M": ["a"] * 10}),            # %100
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


def test_filtrele_kaynak_goruntuye_gore():
    t = Tahminler(["test/a/44000020_00.png", "test/a/44000021_00.png", "test/b/44000020_01.png"],
                  ["a", "a", "b"], {"M": ["a", "b", "a"]})
    f = filtrele(t, ["44000020"])
    assert f.dosyalar == ["test/a/44000021_00.png"]
    assert f.gercek == ["a"] and f.modeller == {"M": ["b"]}
    assert filtrele(t, []) is t
