"""
PCB kusur siniflandirma - EGITIM ve DEGERLENDIRME (Kaggle / Colab GPU)

Alti mimariyi AYNI kosullarda egitir (ayni veri, ayni artirma, ayni epoch,
ayni ogrenme orani, ayni tohum) ve her biri icin raporlar:
  Accuracy, Precision, Recall, Macro-F1, sinif bazli rapor, Confusion Matrix,
  parametre sayisi, model boyutu.
Cikarim suresi ve FPS icin: benchmark.py   |   Grad-CAM icin: gradcam.py

Girdi : prepare_deeppcb.py'nin urettigi klasor (veri/train, veri/val, veri/test)
Cikti : cikti/<model>.pt, cikti/<model>.onnx, cikti/cm_<model>.png,
        cikti/results.json, cikti/classes.txt

Kaggle:
  !pip install -q -U timm onnx onnxscript onnxruntime
  !python train.py --data veri                       # tam egitim
  !python train.py --data veri --epochs 1 --only MobileNetV2   # hizli deneme

En iyi model DOGRULAMA (val) kumesine gore secilir; test kumesi yalnizca
en sonda bir kez olculur.
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from torch.utils.data import DataLoader
from torchvision import transforms as T

MODELS = {
    "MobileNetV1": ("timm", "mobilenetv1_100"),
    "MobileNetV2": ("timm", "mobilenetv2_100"),
    "MobileNetV3-Large": ("timm", "mobilenetv3_large_100"),
    "MobileNetV4-Conv-S": ("timm", "mobilenetv4_conv_small"),
    "ShuffleNetV2": ("torchvision", "shufflenet_v2_x1_0"),
    "EfficientFormer-L1": ("timm", "efficientformer_l1"),
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
IMG = 224


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(name, num_classes, pretrained=True):
    lib, model_id = MODELS[name]
    if lib == "timm":
        return timm.create_model(model_id, pretrained=pretrained, num_classes=num_classes)
    model = getattr(torchvision.models, model_id)(weights="DEFAULT" if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def test_transform():
    return T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])


def get_loaders(root, batch, workers):
    # PCB kusurlari yone bagli olmadigi icin cevirme/dondurme guvenli bir artirmadir.
    train_tf = T.Compose([
        T.RandomResizedCrop(IMG, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])
    root = Path(root)
    train = torchvision.datasets.ImageFolder(root / "train", train_tf)
    val = torchvision.datasets.ImageFolder(root / "val", test_transform())
    test = torchvision.datasets.ImageFolder(root / "test", test_transform())
    assert train.classes == val.classes == test.classes
    kw = dict(batch_size=batch, num_workers=workers, pin_memory=True)
    return (DataLoader(train, shuffle=True, drop_last=True, **kw),
            DataLoader(val, shuffle=False, **kw), DataLoader(test, shuffle=False, **kw), train.classes)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def plot_cm(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(6, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def export_onnx(model, path):
    """ONNX'e aktarir, agirliklari TEK dosyada toplar ve ciktiyi PyTorch ile karsilastirir.

    Yeni torch surumleri agirliklari ayri bir '<model>.onnx.data' dosyasina yazabiliyor.
    O zaman .onnx dosyasi yalnizca grafigi tasir (boyut yanlis olculur) ve cikti
    klasoru .data olmadan tasinirsa model acilmaz. Bu yuzden tek dosyaya birlestirilir.
    Opset 18: yeni disa aktaricinin en dusuk opset'i; 17 istenince donusum basarisiz oluyor.
    """
    import onnx
    import onnxruntime as ort

    x = torch.randn(2, 3, IMG, IMG, generator=torch.Generator().manual_seed(0))
    torch.onnx.export(model, x[:1], str(path), input_names=["input"],
                      output_names=["logits"], opset_version=18)
    data = Path(str(path) + ".data")
    proto = onnx.load(str(path))                # dis veriyi de okur
    onnx.save(proto, str(path))                 # tek dosya olarak yazar
    data.unlink(missing_ok=True)

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x).numpy()
    got = np.concatenate([sess.run(None, {"input": x[i:i + 1].numpy()})[0] for i in range(len(x))])
    diff = float(np.abs(got - ref).max())
    if diff > 1e-3 or not (got.argmax(1) == ref.argmax(1)).all():
        raise RuntimeError(f"ONNX ciktisi PyTorch'tan farkli (en buyuk fark {diff:.2e})")
    return round(path.stat().st_size / 1e6, 2)


def run(name, loaders, classes, args, device, out):
    print(f"\n===== {name} =====")
    set_seed(args.seed)                                    # her model ayni tohumla baslar
    train_dl, val_dl, test_dl = loaders
    model = build_model(name, len(classes)).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl), pct_start=0.15)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best_val, t0, history = -1.0, time.time(), []
    for ep in range(args.epochs):
        model.train()
        total, seen = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * y.numel()
            seen += y.numel()
        yv, pv = predict(model, val_dl, device)
        val_acc = 100 * accuracy_score(yv, pv)
        history.append({"epoch": ep + 1, "loss": round(total / seen, 4), "val_acc": round(val_acc, 2)})
        print(f"  epoch {ep + 1}/{args.epochs}  kayip {total / seen:.3f}  val dogruluk %{val_acc:.2f}")
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), out / f"{name}.pt")
    minutes = (time.time() - t0) / 60

    # Test: en iyi val agirliklariyla, yalnizca bir kez
    model.load_state_dict(torch.load(out / f"{name}.pt", map_location=device))
    yt, pt = predict(model, test_dl, device)
    prec, rec, f1, _ = precision_recall_fscore_support(yt, pt, average="macro", zero_division=0)
    cm = confusion_matrix(yt, pt)
    plot_cm(cm, classes, f"{name} - Confusion Matrix (test)", out / f"cm_{name}.png")
    report = classification_report(yt, pt, target_names=classes, digits=4, zero_division=0)
    (out / f"rapor_{name}.txt").write_text(report)
    print(report)

    model.eval().cpu()
    onnx_path, onnx_mb = out / f"{name}.onnx", None
    try:
        onnx_mb = export_onnx(model, onnx_path)
        print(f"  ONNX: {onnx_path.name} ({onnx_mb} MB), PyTorch ciktisiyla ayni")
    except Exception as e:
        print(f"\n  !!! HATA: {name} ONNX'e aktarilamadi: {e}\n"
              f"  !!! Bu model benchmark.py ve demo.py'de GORUNMEYECEK. Duzeltilmeli.\n")

    return {
        "accuracy": round(100 * accuracy_score(yt, pt), 2),
        "precision_macro": round(100 * prec, 2),
        "recall_macro": round(100 * rec, 2),
        "f1_macro": round(100 * f1, 2),
        "val_accuracy": round(best_val, 2),
        "params_m": round(params / 1e6, 2),
        "size_mb_pt": round((out / f"{name}.pt").stat().st_size / 1e6, 2),
        "size_mb_onnx": onnx_mb,
        "train_min": round(minutes, 1),
        "confusion_matrix": cm.tolist(),
        "history": history,
        "top1": round(100 * accuracy_score(yt, pt), 2),   # demo.py icin
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="veri")
    ap.add_argument("--out", default="cikti")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", nargs="*", help="yalnizca bu modeller")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Cihaz:", device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    *loaders, classes = get_loaders(args.data, args.batch, args.workers)
    (out / "classes.txt").write_text("\n".join(classes))
    (out / "kosullar.json").write_text(json.dumps(vars(args), indent=2))   # rapora konacak ortak kosullar

    res_path = out / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    for name in MODELS:
        if args.only and name not in args.only:
            continue
        results[name] = run(name, loaders, classes, args, device, out)
        res_path.write_text(json.dumps(results, indent=2))

    print("\n===== TEST SONUCLARI =====")
    print(f"{'Model':20s} {'Acc':>6s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'Param(M)':>9s} {'MB':>6s}")
    for n, r in results.items():
        print(f"{n:20s} {r['accuracy']:6.2f} {r['precision_macro']:6.2f} {r['recall_macro']:6.2f} "
              f"{r['f1_macro']:6.2f} {r['params_m']:9.2f} {r['size_mb_pt']:6.2f}")


if __name__ == "__main__":
    main()
