"""
Mobil model karsilastirma projesi - CANLI DEMO (laptop, GPU gerekmez)

Kurulum (bir kez):
  pip install onnxruntime opencv-python numpy pillow

Calistirma (train.py'nin urettigi "cikti" klasoru bu dosyanin yaninda olmali):
  python demo.py --source veri/test   # PCB projesi: test goruntuleri sirayla gosterilir
  python demo.py                      # laptop kamerasi
  python demo.py --source video.mp4   # video dosyasi
  python demo.py --save kayit.mp4     # goruntuyu ayrica dosyaya kaydet (yedek icin)

Ana ekran (veri/test kaynaginda): solda modelin gordugu kusur kesimi, ortada kusurun
geldigi PCB karti (kusurun yeri kutulu), sagda tahmin ve 6 modelin karsilastirmasi.
Kartlar icin DeepPCB/PCBData gerekir (--pcb). Kutular DeepPCB etiketlerinden gelir.

Tuslar:
  1-6  model degistir        b  tum modelleri olc (karsilastirma tablosunu doldurur)
  n / bosluk  sonraki goruntu        p  onceki goruntu        q  cikis
  t  karti kusursuz sablonla yan yana goster (ac/kapa)
  a  ayni kartta 6 modelin tahminleri (ac/kapa)
"""
import argparse
import json
import random
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from kart import (DOGRU, HARIC_VARSAYILAN, YANLIS, ciz_alti_model, ciz_kucuk_kart, ciz_sablon, kart_listesi,
                  kart_sonucu, kart_yukle)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG = 224
W, H = 1280, 720                      # tum ekranlar ayni boyutta; pencere ziplamaz
FONT = cv2.FONT_HERSHEY_SIMPLEX
INK, ACC, SOFT = (61, 33, 20), (31, 80, 180), (120, 110, 100)  # BGR
ZEMIN = (241, 246, 247)


def center_square(frame):
    h, w = frame.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return frame[y:y + s, x:x + s]


def preprocess(square):
    img = cv2.resize(square, (IMG, IMG), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    return img.transpose(2, 0, 1)[None]  # 1x3x224x224


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class Model:
    def __init__(self, name, path, info, threads):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.name = name
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.top1 = info.get("top1")
        self.params = info.get("params_m")
        self.size_mb = path.stat().st_size / 1e6
        self.times = deque(maxlen=30)

    def run(self, x):
        t = time.perf_counter()
        logits = self.sess.run(None, {self.inp: x})[0][0]
        self.times.append((time.perf_counter() - t) * 1000)
        return softmax(logits)

    @property
    def ms(self):
        return float(np.median(self.times)) if self.times else None


class FolderSource:
    """Test klasorundeki goruntuleri sirayla 'kamera' gibi verir (veri/test/<sinif>/*.png)."""

    def __init__(self, root, hold, haric=(), seed=0):
        self.files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")
                            and p.stem.rsplit("_", 1)[0] not in haric)
        if not self.files:
            raise SystemExit(f"{root} icinde goruntu yok")
        random.Random(seed).shuffle(self.files)
        self.hold, self.i, self.t, self.durdur = hold, 0, time.perf_counter(), False

    def next(self, adim=1):
        self.i, self.t = (self.i + adim) % len(self.files), time.perf_counter()

    @property
    def current(self):
        return self.files[self.i]

    def read(self):
        if not self.durdur and time.perf_counter() - self.t > self.hold:
            self.next()
        f = self.current
        return True, cv2.imread(str(f)), f.parent.name

    def release(self):
        pass


class KartBaglami:
    """Kesim dosyasindan kaynak PCB kartina: kart, kusur ve (kart, model) sonuclari onbellekte."""

    def __init__(self, pcb, models, classes):
        self.pcb, self.models, self.classes = Path(pcb), models, classes
        self.harita = {}
        if (self.pcb / "test.txt").exists():
            self.harita = {Path(img).stem: (img, ann) for img, ann in kart_listesi(self.pcb, haric=())}
        else:
            print(f"UYARI: {self.pcb / 'test.txt'} yok; kart gorunumu kapali (DeepPCB klonlanmali ya da --pcb)")
        self.siralar = {ad: i for i, ad in enumerate(self.harita)}
        self.kart, self._sonuc = None, {}

    def bul(self, dosya):
        """.../test/<sinif>/<kart>_<i>.png -> (Kart, Kusur); kart yoksa (None, None)."""
        dosya = Path(dosya)
        ad = dosya.stem.rsplit("_", 1)[0]
        if ad not in self.harita:
            return None, None
        if self.kart is None or self.kart.ad != ad:
            self.kart, self._sonuc = kart_yukle(self.pcb, *self.harita[ad]), {}
        hedef = f"test/{dosya.parent.name}/{dosya.name}"
        return self.kart, next((k for k in self.kart.kusurlar if k.dosya == hedef), None)

    def sonuc(self, j):
        if j not in self._sonuc:
            m = self.models[j]
            self._sonuc[j] = kart_sonucu(lambda x: softmax(m.sess.run(None, {m.inp: x})[0][0]),
                                         self.kart, self.classes)
        return self._sonuc[j]

    def ciz(self, gorunum, cur):
        no, n = self.siralar[self.kart.ad] + 1, len(self.harita)
        if gorunum == "alti":
            return ciz_alti_model(self.kart, {m.name: self.sonuc(j) for j, m in enumerate(self.models)}, no, n)
        return ciz_sablon(self.kart, self.sonuc(cur), self.models[cur].name, no, n)


def _yazi(canvas, metin, xy, olcek=0.5, renk=INK, kalin=1):
    cv2.putText(canvas, metin, xy, FONT, olcek, renk, kalin, cv2.LINE_AA)


def draw(square, models, cur, probs, classes, fps, true=None, kart=None, kusur=None):
    """Ana ekran: kesim (sol), kaynak kart (orta), tahmin (sag ust), karsilastirma (sag alt)."""
    canvas = np.full((H, W, 3), ZEMIN, np.uint8)
    m = models[cur]
    pred = classes[int(np.argmax(probs))]
    ok = None if true is None else pred == true

    # sol: modelin gordugu kesim
    S, x_k, y_k = 520, 20, 50
    canvas[y_k:y_k + S, x_k:x_k + S] = cv2.resize(
        square, (S, S), interpolation=cv2.INTER_NEAREST if true else cv2.INTER_LINEAR)
    _yazi(canvas, "Modelin gordugu kesim (224x224)", (x_k, 36), 0.55, INK, 2)

    # orta: kaynak kart
    B, x_b, y_b = 320, 560, 50
    if kart is not None and kusur is not None:
        renk = ACC if ok is None else (DOGRU if ok else YANLIS)
        canvas[y_b:y_b + B, x_b:x_b + B] = ciz_kucuk_kart(kart, kusur.dosya, B, renk)
        sira = kart.kusurlar.index(kusur) + 1
        _yazi(canvas, f"Kart {kart.ad}  kusur {sira}/{len(kart.kusurlar)}", (x_b, 36), 0.55, INK, 2)
    else:
        cv2.rectangle(canvas, (x_b, y_b), (x_b + B, y_b + B), (215, 215, 215), 1)
        _yazi(canvas, "Kart gorunumu yalnizca", (x_b + 60, y_b + 150), 0.5, SOFT)
        _yazi(canvas, "veri/test kaynaginda", (x_b + 70, y_b + 176), 0.5, SOFT)

    # sag ust: secili model ve tahmin
    x0 = 900
    _yazi(canvas, m.name, (x0, 72), 0.8, INK, 2)
    _yazi(canvas, f"{m.params} M param | {m.size_mb:.1f} MB | Top-1 %{m.top1}", (x0, 98), 0.42, SOFT)
    _yazi(canvas, f"{m.ms:.1f} ms", (x0, 150), 1.2, ACC, 3)
    _yazi(canvas, f"model {1000 / m.ms:.0f} FPS   toplam {fps:.0f} FPS", (x0, 176), 0.45, SOFT)
    _yazi(canvas, "TAHMIN", (x0, 212), 0.45, SOFT)
    ilk_renk = INK if ok is None else (DOGRU if ok else YANLIS)
    for i, k in enumerate(np.argsort(probs)[::-1][:3]):
        y = 240 + i * 34
        p = float(probs[k])
        cv2.rectangle(canvas, (x0, y - 14), (x0 + int(p * 340), y + 8), (205, 225, 240), -1)
        _yazi(canvas, f"{classes[k]}  %{p * 100:.0f}", (x0 + 6, y + 3), 0.58, INK if i else ilk_renk,
              2 if i == 0 else 1)
    if ok is not None:
        _yazi(canvas, f"gercek: {true}  ->  {'DOGRU' if ok else 'YANLIS'}", (x0, 352), 0.55,
              DOGRU if ok else YANLIS, 2)

    # sag alt: karsilastirma
    x1, y = 560, 420
    _yazi(canvas, "KARSILASTIRMA  (b: hepsini ayni kesimde olc)", (x1, y), 0.5, SOFT)
    for label, dx in (("model", 22), ("Top-1 (test)", 250), ("ms", 380)):
        _yazi(canvas, label, (x1 + dx, y + 26), 0.45, SOFT)
    measured = [mm.ms for mm in models if mm.ms]
    slowest = max(measured) if measured else 1.0
    for i, mm in enumerate(models):
        yy = y + 56 + i * 34
        col = ACC if i == cur else INK
        _yazi(canvas, f"{i + 1}  {mm.name}", (x1, yy), 0.55, col, 2 if i == cur else 1)
        _yazi(canvas, f"%{mm.top1}", (x1 + 250, yy), 0.55, col, 1)
        if mm.ms:
            _yazi(canvas, f"{mm.ms:5.1f}", (x1 + 370, yy), 0.55, col, 1)
            cv2.rectangle(canvas, (x1 + 440, yy - 12), (x1 + 440 + int(250 * mm.ms / slowest), yy), col, -1)
        else:
            _yazi(canvas, "  -", (x1 + 370, yy), 0.55, SOFT, 1)

    _yazi(canvas, "1-6 model   n / bosluk sonraki   p onceki   b olc   t sablon   a 6 model   q cikis",
          (20, 610), 0.5, SOFT)
    _yazi(canvas, "Kutular DeepPCB etiketlerinden gelir; model kusuru bulmaz, yalnizca siniflandirir.",
          (20, 640), 0.45, SOFT)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="cikti", help="train.py cikti klasoru")
    ap.add_argument("--source", default="0", help="kamera numarasi ya da video dosyasi")
    ap.add_argument("--threads", type=int, default=4, help="CPU is parcacigi sayisi")
    ap.add_argument("--save", help="ekrani bu mp4 dosyasina kaydet")
    ap.add_argument("--no-window", action="store_true", help="pencere acma (yalnizca --save ile)")
    ap.add_argument("--hold", type=float, default=2.0, help="klasor kaynaginda her goruntunun ekranda kalma suresi (sn)")
    ap.add_argument("--max-frames", type=int, default=0, help="--no-window ile kac kare kaydedilecegi")
    ap.add_argument("--pcb", default="DeepPCB/PCBData", help="kart gorunumu icin DeepPCB/PCBData klasoru")
    ap.add_argument("--haric", nargs="*", default=list(HARIC_VARSAYILAN),
                    help="gosterilmeyecek kartlar (varsayilan: uzerine yazi cizilmis 44000020)")
    ap.add_argument("--gorunum", choices=["ana", "sablon", "alti"], default="ana", help="baslangic gorunumu")
    args = ap.parse_args()

    d = Path(args.dir)
    classes = (d / "classes.txt").read_text(encoding="utf-8").splitlines()
    results = json.loads((d / "results.json").read_text())
    models = [Model(n, d / f"{n}.onnx", info, args.threads)
              for n, info in results.items() if (d / f"{n}.onnx").exists()]
    if not models:
        raise SystemExit(f"{d} klasorunde .onnx model bulunamadi. Once train.py calistirilmali.")
    print("Yuklenen modeller:", ", ".join(m.name for m in models))
    for m in models:  # isinma: ilk calistirma yavas olur, olculen sureleri bozmasin
        for _ in range(3):
            m.sess.run(None, {m.inp: np.zeros((1, 3, IMG, IMG), np.float32)})

    is_folder = Path(args.source).is_dir()
    if is_folder:
        cap = FolderSource(args.source, args.hold, args.haric)
    else:
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
        if not cap.isOpened():
            raise SystemExit(f"Kaynak acilamadi: {args.source}")
    is_file = not args.source.isdigit() and not is_folder
    baglam = KartBaglami(args.pcb, models, classes) if is_folder else None

    gorunum, tuval = args.gorunum, None      # ana | sablon | alti
    writer, cur, last, fps, n_frames = None, 0, time.perf_counter(), 0.0, 0
    while True:
        n_frames += 1
        if args.no_window and args.max_frames and n_frames > args.max_frames:
            break
        kart = kusur = None
        if is_folder and baglam:
            kart, kusur = baglam.bul(cap.current)
        if gorunum != "ana" and kart is None:
            gorunum = "ana"                  # kart yoksa sablon/6 model gosterilemez
        if gorunum != "ana":
            if tuval is None:                # yalnizca kart/model/gorunum degisince yeniden ciz
                tuval = baglam.ciz(gorunum, cur)
            canvas = tuval
        else:
            true = None
            if is_folder:
                ok, frame, true = cap.read()
                kart, kusur = baglam.bul(cap.current) if baglam else (None, None)
            else:
                ok, frame = cap.read()
            if not ok:
                if is_file and not args.no_window:  # video bitince basa sar
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            square = center_square(frame)
            x = preprocess(square)
            probs = models[cur].run(x)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1 / max(now - last, 1e-6)
            last = now
            canvas = draw(square, models, cur, probs, classes, fps, true, kart, kusur)

        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H))
            writer.write(canvas)
        if args.no_window:
            continue

        cv2.imshow("Mobil model karsilastirma", canvas)
        key = cv2.waitKey(30 if gorunum != "ana" else 1) & 0xFF
        if key == ord("q"):
            break
        if ord("1") <= key < ord("1") + len(models):
            cur, tuval = key - ord("1"), None
        if key in (ord("n"), ord(" "), ord("p")) and is_folder:  # sonraki / onceki goruntu
            cap.next(-1 if key == ord("p") else 1)
            tuval = None
        if key in (ord("t"), ord("a")) and kart is not None:
            hedef = "sablon" if key == ord("t") else "alti"
            gorunum = "ana" if gorunum == hedef else hedef
            if is_folder:
                cap.durdur = gorunum != "ana"   # sablon/6 model acikken otomatik ilerleme durur
                cap.t = time.perf_counter()
            tuval, last = None, time.perf_counter()
        if key == ord("b") and gorunum == "ana":  # ayni kare uzerinde tum modelleri olc
            for m in models:
                m.times.clear()
                for _ in range(25):
                    m.run(x)
            last = time.perf_counter()

    cap.release()
    if writer:
        writer.release()
    if not args.no_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
