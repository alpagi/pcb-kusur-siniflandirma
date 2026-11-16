"""
PCB kusur siniflandirma - GRAD-CAM gorsellestirme

Her model icin, modelin karar verirken goruntunun neresine baktigini gosteren
isi haritasi uretir. Ayni test goruntuleri tum modellere verilir; cikti tek bir
izgara resmidir (satir: goruntu, sutun: model).

  python gradcam.py --data veri --dir cikti --per-class 2

Cikti: cikti/gradcam.png
train.py ile ayni klasorde olmali (model tanimlarini oradan alir).
"""
import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from train import IMG, MODELS, build_model, test_transform


def features_and_logits(model, name, x):
    """Son ozellik haritasini ve cikisi ayri ayri dondurur."""
    lib, _ = MODELS[name]
    if lib == "timm":
        feats = model.forward_features(x)
        return feats, model.forward_head(feats)
    feats = model.conv5(model.stage4(model.stage3(model.stage2(model.maxpool(model.conv1(x))))))
    return feats, model.fc(feats.mean([2, 3]))


def grad_cam(model, name, x):
    """x: 1x3xHxW. Doner: (isi haritasi HxW [0,1], tahmin edilen sinif, olasilik)."""
    feats, logits = features_and_logits(model, name, x)
    if isinstance(logits, (tuple, list)):
        logits = sum(logits) / len(logits)
    prob = logits.softmax(1)
    cls = int(prob.argmax(1))
    grads = torch.autograd.grad(logits[0, cls], feats)[0]
    if feats.ndim == 3:                      # transformer: (1, N, C) -> (1, C, s, s)
        s = int(feats.shape[1] ** 0.5)
        feats = feats.transpose(1, 2).reshape(1, -1, s, s)
        grads = grads.transpose(1, 2).reshape(1, -1, s, s)
    weights = grads.mean((2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().numpy(), cls, float(prob[0, cls])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="veri")
    ap.add_argument("--dir", default="cikti")
    ap.add_argument("--per-class", type=int, default=2, help="her siniftan kac test goruntusu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--files", nargs="+", help="rastgele ornek yerine bu goruntuler (gercek sinif = klasor adi)")
    ap.add_argument("--out", help="cikti dosyasi (varsayilan: <dir>/gradcam.png)")
    args = ap.parse_args()

    d = Path(args.dir)
    classes = (d / "classes.txt").read_text().splitlines()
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

    names = [n for n in MODELS if (d / f"{n}.pt").exists()]
    models = {}
    for n in names:
        m = build_model(n, len(classes), pretrained=False)
        m.load_state_dict(torch.load(d / f"{n}.pt", map_location="cpu"))
        models[n] = m.eval()

    tf = test_transform()
    fig, axes = plt.subplots(len(samples), len(names) + 1,
                             figsize=(2.2 * (len(names) + 1), 2.3 * len(samples)), squeeze=False)
    for r, (path, true) in enumerate(samples):
        img = Image.open(path).convert("RGB").resize((IMG, IMG))
        axes[r, 0].imshow(img)
        axes[r, 0].set_title(f"gercek: {true}", fontsize=9)
        x = tf(img).unsqueeze(0)
        for c, n in enumerate(names, start=1):
            cam, cls, p = grad_cam(models[n], n, x)
            axes[r, c].imshow(img)
            axes[r, c].imshow(cam, cmap="jet", alpha=0.45)
            ok = classes[cls] == true
            axes[r, c].set_title(f"{n if r == 0 else ''}\n{classes[cls]} %{p * 100:.0f}",
                                 fontsize=8, color="green" if ok else "red")
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    out_path = Path(args.out) if args.out else d / "gradcam.png"
    fig.savefig(out_path, dpi=150)
    print("Kaydedildi:", out_path)


if __name__ == "__main__":
    main()
