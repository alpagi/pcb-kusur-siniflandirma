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
