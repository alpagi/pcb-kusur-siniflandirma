"""
Mobil model karsilastirma projesi - CANLI DEMO (laptop, GPU gerekmez)

Kurulum (bir kez):
  pip install onnxruntime opencv-python numpy pillow

Calistirma (train.py'nin urettigi "cikti" klasoru bu dosyanin yaninda olmali):
  python demo.py --source veri/test   # PCB projesi: test goruntuleri sirayla gosterilir
  python demo.py --source veri/test --mod kart   # dogrudan tam kart modunda basla
  python demo.py                      # laptop kamerasi
  python demo.py --source video.mp4   # video dosyasi
  python demo.py --save kayit.mp4     # goruntuyu ayrica dosyaya kaydet (yedek icin)

Tuslar:
  1-6  model degistir        b  tum modelleri olc (karsilastirma tablosunu doldurur)
  n / bosluk  sonraki goruntu (klasor kaynaginda)        q  cikis
  k  kesim modu <-> tam kart modu (DeepPCB/PCBData gerekir, --pcb)
  Kart modunda:  n / bosluk sonraki kart, p onceki kart,
                 t sablonla yan yana (ac/kapa), a 6 model birden (ac/kapa)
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

from kart import HARIC_VARSAYILAN, ciz_alti_model, ciz_kart, ciz_sablon, kart_listesi, kart_sonucu, kart_yukle

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG = 224
FONT = cv2.FONT_HERSHEY_SIMPLEX
INK, ACC, SOFT, GOOD = (61, 33, 20), (31, 80, 180), (120, 110, 100), (60, 140, 60)  # BGR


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

    def __init__(self, root, hold, seed=0):
        self.files = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        if not self.files:
            raise SystemExit(f"{root} icinde goruntu yok")
        random.Random(seed).shuffle(self.files)
        self.hold, self.i, self.t = hold, 0, time.perf_counter()

    def next(self):
        self.i, self.t = (self.i + 1) % len(self.files), time.perf_counter()

    def read(self):
        if time.perf_counter() - self.t > self.hold:
            self.next()
        f = self.files[self.i]
        return True, cv2.imread(str(f)), f.parent.name

    def release(self):
        pass


def draw(square, models, cur, probs, classes, fps, true=None, size=640, panel=520):
    view = cv2.resize(square, (size, size), interpolation=cv2.INTER_NEAREST if true else cv2.INTER_LINEAR)
    canvas = np.full((size, size + panel, 3), (241, 246, 247), np.uint8)
    canvas[:, :size] = view
    x0 = size + 24
    m = models[cur]

    cv2.putText(canvas, m.name, (x0, 44), FONT, 0.95, INK, 2, cv2.LINE_AA)
    sub = f"{m.params} M parametre | {m.size_mb:.1f} MB | test Top-1 %{m.top1}"
    cv2.putText(canvas, sub, (x0, 72), FONT, 0.48, SOFT, 1, cv2.LINE_AA)

    cv2.putText(canvas, f"{m.ms:.1f} ms", (x0, 132), FONT, 1.3, ACC, 3, cv2.LINE_AA)
    cv2.putText(canvas, f"model: {1000 / m.ms:.0f} FPS   toplam: {fps:.0f} FPS",
                (x0, 160), FONT, 0.5, SOFT, 1, cv2.LINE_AA)

    cv2.putText(canvas, "TAHMIN", (x0, 204), FONT, 0.5, SOFT, 1, cv2.LINE_AA)
    if true is not None:
        ok = classes[int(np.argmax(probs))] == true
        cv2.putText(canvas, f"gercek: {true}  ->  {'DOGRU' if ok else 'YANLIS'}", (x0 + 90, 204),
                    FONT, 0.5, GOOD if ok else (40, 40, 200), 2, cv2.LINE_AA)
    for i, k in enumerate(np.argsort(probs)[::-1][:3]):
        y = 232 + i * 38
        p = float(probs[k])
        cv2.rectangle(canvas, (x0, y - 14), (x0 + int(p * (panel - 48)), y + 8), (205, 225, 240), -1)
        cv2.putText(canvas, f"{classes[k].replace('_', ' ')}  %{p * 100:.0f}", (x0 + 6, y + 3),
                    FONT, 0.58, INK if i else GOOD, 2 if i == 0 else 1, cv2.LINE_AA)

    y = 372
    cv2.putText(canvas, "KARSILASTIRMA  (b: hepsini olc)", (x0, y), FONT, 0.5, SOFT, 1, cv2.LINE_AA)
    for label, dx in (("model", 22), ("Top-1", 232), ("ms", 318)):
        cv2.putText(canvas, label, (x0 + dx, y + 26), FONT, 0.45, SOFT, 1, cv2.LINE_AA)
    measured = [mm.ms for mm in models if mm.ms]
    slowest = max(measured) if measured else 1.0
    for i, mm in enumerate(models):
        yy = y + 52 + i * 30
        col = ACC if i == cur else INK
        cv2.putText(canvas, f"{i + 1}  {mm.name}", (x0, yy), FONT, 0.5, col, 2 if i == cur else 1, cv2.LINE_AA)
        cv2.putText(canvas, f"%{mm.top1}", (x0 + 232, yy), FONT, 0.5, col, 1, cv2.LINE_AA)
        if mm.ms:
            cv2.putText(canvas, f"{mm.ms:5.1f}", (x0 + 310, yy), FONT, 0.5, col, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (x0 + 372, yy - 10), (x0 + 372 + int(100 * mm.ms / slowest), yy), col, -1)
        else:
            cv2.putText(canvas, "  -", (x0 + 310, yy), FONT, 0.5, SOFT, 1, cv2.LINE_AA)

    cv2.putText(canvas, "1-6: model   b: olc   q: cikis", (x0, size - 20), FONT, 0.48, SOFT, 1, cv2.LINE_AA)
    return canvas


class KartModu:
    """Tam kart modu durumu: hangi kart, hangi ekran; (kart, model) sonuclari onbellekte."""

    def __init__(self, pcb, haric, models, classes):
        self.pcb, self.models, self.classes = Path(pcb), models, classes
        if not (self.pcb / "test.txt").exists():
            raise SystemExit(f"HATA: {self.pcb / 'test.txt'} yok. DeepPCB klonlanmali ya da --pcb verilmeli.")
        self.liste = kart_listesi(self.pcb, haric)
        self.i, self.ekran = 0, "panel"            # panel | sablon | alti
        self._kart, self._kart_i, self._sonuc = None, None, {}

    def kart(self):
        if self._kart_i != self.i:
            self._kart, self._kart_i, self._sonuc = kart_yukle(self.pcb, *self.liste[self.i]), self.i, {}
        return self._kart

    def sonuc(self, j):
        if j not in self._sonuc:
            m = self.models[j]
            self._sonuc[j] = kart_sonucu(lambda x: softmax(m.sess.run(None, {m.inp: x})[0][0]),
                                         self.kart(), self.classes)
        return self._sonuc[j]

    def ciz(self, cur):
        k, no, n = self.kart(), self.i + 1, len(self.liste)
        if self.ekran == "alti":
            return ciz_alti_model(k, {m.name: self.sonuc(j) for j, m in enumerate(self.models)}, no, n)
        f = ciz_sablon if self.ekran == "sablon" else ciz_kart
        return f(k, self.sonuc(cur), self.models[cur].name, no, n)

    def tus(self, key):
        """Kart moduna ozgu tuslar. Doner: ekran yeniden cizilmeli mi."""
        if key in (ord("n"), ord(" ")):
            self.i = (self.i + 1) % len(self.liste)
        elif key == ord("p"):
            self.i = (self.i - 1) % len(self.liste)
        elif key == ord("t"):
            self.ekran = "panel" if self.ekran == "sablon" else "sablon"
        elif key == ord("a"):
            self.ekran = "panel" if self.ekran == "alti" else "alti"
        else:
            return False
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="cikti", help="train.py cikti klasoru")
    ap.add_argument("--source", default="0", help="kamera numarasi ya da video dosyasi")
    ap.add_argument("--threads", type=int, default=4, help="CPU is parcacigi sayisi")
    ap.add_argument("--save", help="ekrani bu mp4 dosyasina kaydet")
    ap.add_argument("--no-window", action="store_true", help="pencere acma (yalnizca --save ile)")
    ap.add_argument("--hold", type=float, default=2.0, help="klasor kaynaginda her goruntunun ekranda kalma suresi (sn)")
    ap.add_argument("--max-frames", type=int, default=0, help="--no-window ile kac kare kaydedilecegi")
    ap.add_argument("--mod", choices=["kesim", "kart"], default="kesim", help="baslangic modu")
    ap.add_argument("--pcb", default="DeepPCB/PCBData", help="tam kart modu icin DeepPCB/PCBData klasoru")
    ap.add_argument("--haric", nargs="*", default=list(HARIC_VARSAYILAN),
                    help="kart modunda gosterilmeyecek kartlar (varsayilan: uzerine yazi cizilmis 44000020)")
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
        cap = FolderSource(args.source, args.hold)
    else:
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
        if not cap.isOpened():
            raise SystemExit(f"Kaynak acilamadi: {args.source}")
    is_file = not args.source.isdigit() and not is_folder

    kart_m = KartModu(args.pcb, args.haric, models, classes) if args.mod == "kart" else None
    mod, kart_tuval = args.mod, None
    writer, cur, last, fps, n_frames = None, 0, time.perf_counter(), 0.0, 0
    while True:
        n_frames += 1
        if args.no_window and args.max_frames and n_frames > args.max_frames:
            break
        if mod == "kart":
            if kart_tuval is None:           # yalnizca kart/model/ekran degisince yeniden ciz
                kart_tuval = kart_m.ciz(cur)
            canvas = kart_tuval
        else:
            true = None
            if is_folder:
                ok, frame, true = cap.read()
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
            canvas = draw(square, models, cur, probs, classes, fps, true)

        if args.save:
            if writer is None:
                h, w = canvas.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
                boyut = (w, h)
            writer.write(canvas if canvas.shape[1::-1] == boyut else cv2.resize(canvas, boyut))
        if args.no_window:
            continue

        cv2.imshow("Mobil model karsilastirma", canvas)
        key = cv2.waitKey(30 if mod == "kart" else 1) & 0xFF
        if key == ord("q"):
            break
        if ord("1") <= key < ord("1") + len(models):
            cur = key - ord("1")
            kart_tuval = None
        if key == ord("k"):                  # kesim <-> kart
            mod = "kesim" if mod == "kart" else "kart"
            if mod == "kart" and kart_m is None:
                kart_m = KartModu(args.pcb, args.haric, models, classes)
            kart_tuval, last = None, time.perf_counter()
            continue
        if mod == "kart":
            if kart_m.tus(key):
                kart_tuval = None
            continue
        if key in (ord("n"), ord(" ")) and is_folder:  # sonraki goruntu
            cap.next()
        if key == ord("b"):  # ayni kare uzerinde tum modelleri olc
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
