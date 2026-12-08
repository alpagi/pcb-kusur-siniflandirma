import csv
import json

import numpy as np
import onnx
import pytest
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
    pytest.importorskip("torch", reason="PyTorch kurulu degil (requirements-torch.txt)")
    from train import test_transform
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8))
    assert np.allclose(on_isle(img), test_transform()(img).unsqueeze(0).numpy(), atol=1e-6)


def test_goruntu_listesi(tmp_path):
    renkli_veri(tmp_path)
    assert goruntu_listesi(tmp_path, ["mavi", "kirmizi"]) == [
        ("test/mavi/a.png", "mavi"), ("test/kirmizi/a.png", "kirmizi")]


def test_goruntu_listesi_sinif_uyusmazligi(tmp_path):
    renkli_veri(tmp_path)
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
