"""
DeepPCB -> siniflandirma verisi

DeepPCB'de her 640x640 goruntu icin kusurlarin kutulari (x1 y1 x2 y2 tur) verilir.
Bu betik her kusuru goruntuden keser ve turune gore klasorlere kaydeder:

  veri/train/<sinif>/...   egitim
  veri/val/<sinif>/...     dogrulama (model secimi icin)
  veri/test/<sinif>/...    test (yalnizca son olcum icin)

Sizinti (leakage) onlemi:
  - Orijinal ayrim korunur: trainval.txt -> train + val, test.txt -> test.
  - train/val ayrimi GORUNTU duzeyinde yapilir; ayni goruntuden kesilen
    kusurlarin hepsi ayni kumeye gider.

Kullanim:
  git clone https://github.com/tangsanli5201/DeepPCB.git
  pip install pillow
  python prepare_deeppcb.py --src DeepPCB/PCBData --out veri
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from PIL import Image

CLASSES = {1: "open", 2: "short", 3: "mousebite", 4: "spur", 5: "copper", 6: "pinhole"}


def read_list(src, name):
    pairs = []
    for line in (src / name).read_text().split("\n"):
        if line.strip():
            img, ann = line.split()
            pairs.append((img, ann))
    return pairs


def find_image(src, rel):
    """Listede '000.jpg' yazar, dosyanin adi '000_test.jpg' olur."""
    p = src / rel
    if p.exists():
        return p
    alt = p.with_name(p.stem + "_test.jpg")
    if alt.exists():
        return alt
    raise FileNotFoundError(p)


def crop_box(img, box, min_side, margin):
    """Kusuru ortalayan kare pencere keser (biraz cevre baglamiyla)."""
    x1, y1, x2, y2 = box
    side = max(min_side, int(max(x2 - x1, y2 - y1) * margin))
    side = min(side, img.width, img.height)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = int(min(max(cx - side / 2, 0), img.width - side))
    top = int(min(max(cy - side / 2, 0), img.height - side))
    return img.crop((left, top, left + side, top + side))


def export(src, pairs, out_dir, args):
    counts = Counter()
    for rel_img, rel_ann in pairs:
        img = Image.open(find_image(src, rel_img)).convert("RGB")
        stem = Path(rel_img).stem
        for i, line in enumerate((src / rel_ann).read_text().splitlines()):
            nums = [int(n) for n in re.findall(r"-?\d+", line)]
            if len(nums) != 5 or nums[4] not in CLASSES:
                continue
            cls = CLASSES[nums[4]]
            d = out_dir / cls
            d.mkdir(parents=True, exist_ok=True)
            patch = crop_box(img, nums[:4], args.min_side, args.margin)
            patch.resize((args.size, args.size), Image.BICUBIC).save(d / f"{stem}_{i:02d}.png")
            counts[cls] += 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="DeepPCB/PCBData")
    ap.add_argument("--out", default="veri")
    ap.add_argument("--size", type=int, default=224, help="kaydedilen parca boyutu")
    ap.add_argument("--min-side", type=int, default=64, help="en kucuk kesme penceresi (piksel)")
    ap.add_argument("--margin", type=float, default=1.6, help="kutu cevresindeki pay carpani")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    trainval = read_list(src, "trainval.txt")
    test = read_list(src, "test.txt")

    random.Random(args.seed).shuffle(trainval)          # goruntu duzeyinde ayrim
    n_val = int(len(trainval) * args.val_ratio)
    splits = {"val": trainval[:n_val], "train": trainval[n_val:], "test": test}

    used = [set(p[0] for p in s) for s in splits.values()]
    assert not (used[0] & used[1] or used[0] & used[2] or used[1] & used[2]), "kumeler arasi sizinti!"

    summary = {}
    for name, pairs in splits.items():
        counts = export(src, pairs, out / name, args)
        summary[name] = {"goruntu": len(pairs), "kusur": sum(counts.values()), **dict(sorted(counts.items()))}
        print(f"{name:5s}: {len(pairs):4d} goruntu -> {sum(counts.values()):5d} kusur  {dict(sorted(counts.items()))}")
    (out / "ozet.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
