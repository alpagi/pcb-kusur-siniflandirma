# PCB Kusur Sınıflandırma Projesi

Bu dosya projenin bağlamını taşır. Kullanıcıyla Türkçe konuş.

## Proje nedir?

Üniversite dersi için 3 kişilik ekip projesi. Altı hafif (mobil) mimari, PCB kusur türü
sınıflandırmasında **aynı eğitim ve test koşullarında** karşılaştırılacak ve sonuçlar
laptopta canlı gösterilecek.

- **Veri seti:** DeepPCB (hoca bu veri setiyle onayladı). https://github.com/tangsanli5201/DeepPCB
- **Görev:** Sınıflandırma. DeepPCB kutu (tespit) etiketlidir; her kusur görüntüden kesilip
  tek etiketli örneğe çevrilir.
- **Sınıflar (6):** open, short, mousebite, spur, copper, pinhole
- **Modeller:** MobileNetV1, MobileNetV2, MobileNetV3-Large, MobileNetV4-Conv-S,
  EfficientFormer-L1 (`timm`); ShuffleNetV2 (`torchvision`). Hepsi ImageNet ön eğitimli,
  ince ayar yapılır. ShuffleNetV1'in hazır ağırlığı yok, bu yüzden V2 kullanılıyor.

## Hocanın istekleri (hepsi karşılanmalı)

1. Mimariler aynı eğitim ve test koşullarında karşılaştırılacak.
2. Raporlanacak: Accuracy, Precision, Recall, Macro-F1, Confusion Matrix.
3. Raporlanacak: parametre sayısı, model boyutu, çıkarım süresi, FPS.
4. Mümkünse Grad-CAM görselleştirmeleri.
5. Aynı PCB görüntüsünden kesilen kusur bölgeleri eğitim ve test kümelerine karışmayacak;
   orijinal eğitim-test ayrımı korunacak.
6. DeepPCB üzerindeki literatür incelenip sonuçlar karşılaştırılacak.

## Dosyalar

| Dosya | İşi | Nerede çalışır | Durum |
|---|---|---|---|
| `prepare_deeppcb.py` | Kusurları keser, `veri/train|val|test/<sınıf>/` oluşturur | Her yerde (Pillow) | Gerçek veride çalıştırıldı, doğru |
| `train.py` | 6 modeli eğitir, metrikleri ve karışıklık matrislerini üretir, ONNX'e aktarır | Kaggle/Colab GPU | Kaggle T4'te seed 42, 43, 44 tam eğitim yapıldı |
| `gradcam.py` | 6 modelin Grad-CAM ızgarası; `--files` ile belirli görüntüler, `--out` ile çıktı adı | GPU ya da CPU (PyTorch) | Gerçek modellerle çalıştı (`cikti/gradcam.png`, `analiz/gradcam_hatalar.png`) |
| `benchmark.py` | ONNX modellerin CPU gecikmesi ve FPS'i, `tablo.csv` | Demo laptopu (onnxruntime) | Gerçek modellerle ön ölçüm (pilde); kesin ölçüm yapılacak |
| `evaluate.py` | ONNX modelleri test kümesinde çalıştırır, `<cikti>/tahminler.csv` (görüntü başına tahmin) | Mac CPU (onnxruntime) | 3 seed × 6 model; `results.json`'a en çok 0,09 puan fark (fp16/fp32) |
| `istatistik.py` | Metrikler, ortalama ± sapma, kesin McNemar, Holm | Her yerde | Testli |
| `analiz.py` | 3 seed ana tablo, McNemar, hata galerisi, `--haric` duyarlılık tablosu → `analiz/` | Mac | Çalıştırıldı |
| `kaggle/pcb_egitim.ipynb`, `kaggle/pcb_seedler.ipynb` | Kaggle not defterleri (tam eğitim / yalnızca seed 43-44) | Kaggle | Kullanıldı |
| `tests/` | pytest testleri (50; PyTorch yoksa 1'i atlanır) | `.venv/bin/python -m pytest -q` | Hepsi geçiyor |
| `requirements.txt`, `requirements-torch.txt` | Doğrulanmış paket sürümleri (hafif / PyTorch'lu) | Her yerde | |
| `docs/KURULUM_WINDOWS.md` | Diğer PC (Windows) kurulum, demo, kesin hız ölçümü rehberi | Windows | Yazıldı; Windows'ta henüz denenmedi |
| `demo.py` | Canlı gösterim (tek pencere 1280×720): kesim + kaynak kart (kusur kutulu) + tahmin + 6 model karşılaştırması; `t` şablon, `a` 6 model | Demo laptopu (onnxruntime + OpenCV + Pillow) | Testli, headless çalıştı (24.11.2026); pencereli deneme ve Windows denemesi bekleniyor. Yedek video yok |
| `kart.py` | Kart görünümü: test kartları, kesimler (prepare ile birebir), sonuçlar, küçük kart / şablon / 6 model çizimi | Demo laptopu | Testli (kesimler `veri/test` ile piksel piksel aynı) |
| `rapor/sekiller.py` | Final raporun sayıları (`rapor/final/veri/sayilar.json`, Türkçe biçim) ve şekilleri (`rapor/final/sekiller/`); Grad-CAM'i seed 42 `.pt` modelleriyle yeniden çizer, demo ekranlarını ve `demo.json`'u üretir | Mac (PyTorch + `cikti/*.pt`; yoksa `--gradcam-yok`) | Testli. Her çalıştırmada demo PNG'leri yeni sürelerle değişir; istenmiyorsa `--demo-yok` |
| `rapor/kontrol.py` | PDF metninde ana tablo ve 44000020 hariç tablo değerlerini (18 değer) arar | Her yerde (pypdf) | Testli |
| `rapor/final/` | Final ön rapor: Typst kaynağı (`main.typ`, `ortak.typ`, `bolumler/`, `kaynaklar.bib`), şekiller, `PCB_final_on_rapor.pdf` | `typst` (brew) | Yazıldı (08.12.2026), 27 sayfa; eğitim eğrileri ve eğitim ayarları tablosu eklendi |

## Sürüm kontrolü (GitHub, gizli repo)

- Repo: https://github.com/alpagi/pcb-kusur-siniflandirma (gizli). `gh` ile giriş yapıldı.
- `main`: çalışan, doğrulanmış hal. `v1-temel` etiketi = 16.11.2026'daki temel sürüm.
- `ek-ozellikler`: ek özelliklerin geliştirildiği dal. Her alt proje bitip doğrulanınca
  `main`'e birleştirilir ve yeni etiket konur.
- Repoya girmeyenler: `veri/`, `DeepPCB/`, `.venv/`, zip'ler, `.pt`/`.onnx` (bkz. `.gitignore`).
  Veri `prepare_deeppcb.py` ile birebir yeniden üretilir.
- Eğitilmiş modeller GitHub Release'te: `v1-temel` → `cikti_v1_seed42.zip` (proje klasörüne
  açınca `cikti/` oluşur); `v2-bilimsel` → `cikti_seeds_43_44.zip` (`cikti_s43/`, `cikti_s44/`).
- `v2-bilimsel` etiketi (16.11.2026): alt proje 1 `main`'e birleştirildi.
- `v3-kart-literatur` etiketi: tam kart modu + literatür raporu. `v4-final-on-rapor` etiketi
  (08.12.2026): final ön rapor (`rapor/`) `main`'e birleştirildi.
- Temel sürüme dönmek: `git switch main` (ya da `git checkout v1-temel`).

## Ek özellikler (sıra kullanıcıyla kararlaştırıldı)

1. Değerlendirme modülü + bilimsel sağlamlık (3 seed, McNemar, hata galerisi):
   `docs/superpowers/specs/2026-11-16-bilimsel-saglamlik-design.md`
2. INT8 nicemleme
3. Bozulmalara karşı sağlamlık testi
4. Demoda tam kart modu (kutular DeepPCB etiketlerinden gelir; model tespit değil sınıflandırma yapar)

Ana tablo kararı: 3 seed ortalaması ± sapma. Demo, hız ve Grad-CAM seed 42 modelleriyle.

**Öncelik kararları (24.11.2026):** Teslim 2 haftadan fazla. Ağır işler (INT8 nicemleme,
sağlamlık testi) **başka bir PC'de** yapılacak; bu Mac'te hafif işler. **Canlı demo diğer PC'de**
yapılacak, bu yüzden kesin hız ölçümü de orada (demo cihazında) yapılmalı. Sıra: önce tam kart
modu (bu Mac), sonra literatür, rapor/sunum; diğer PC için kurulum rehberi hazırlanacak.
INT8 için val denemesi yarım kaldı (seed 42 val: ShuffleV2 kayıpsız; EffF en iyi
Percentile + yalnızca Conv/MatMul/Gemm ile −0,57; MobileNetV2 her ayarda ~−5 puan, çözülmedi).

### Alt proje 1 sonuçları (3 seed: 42, 43, 44; fp32 ONNX, Mac CPU)

```bash
.venv/bin/python evaluate.py --dir cikti cikti_s43 cikti_s44 --data veri
.venv/bin/python analiz.py --dir cikti cikti_s43 cikti_s44 --data veri --haric 44000020
.venv/bin/python gradcam.py --dir cikti --files $(cat analiz/en_zor_8.txt) --out analiz/gradcam_hatalar.png
```

| Model | Acc (orijinal test, 3140) | Acc (44000020 hariç, 3131) | Macro-F1 (orijinal) |
|---|---|---|---|
| MobileNetV1 | 98,84 ± 0,08 | 98,94 ± 0,04 | 98,82 ± 0,07 |
| MobileNetV2 | 98,68 ± 0,14 | 98,79 ± 0,15 | 98,67 ± 0,15 |
| MobileNetV3-Large | 98,54 ± 0,08 | 98,80 ± 0,08 | 98,54 ± 0,07 |
| MobileNetV4-Conv-S | 98,91 ± 0,07 | 99,11 ± 0,10 | 98,89 ± 0,06 |
| ShuffleNetV2 | 99,00 ± 0,08 | 99,16 ± 0,08 | 99,01 ± 0,07 |
| EfficientFormer-L1 | 99,07 ± 0,13 | 99,13 ± 0,13 | 99,08 ± 0,13 |

- **McNemar (Holm, 15 çift, her seed ayrı):** hiçbir çift 2 ya da 3 seed'de anlamlı değil.
  Yalnızca seed 44'te EffF–V2 (p=0,040) ve EffF–V3-L (p=0,014) anlamlı. 44000020 hariç
  tutulunca hiçbir seed'de hiçbir çift anlamlı değil. **Sonuç: doğruluk farkları tutarlı
  biçimde anlamlı değil; karşılaştırmayı hız ve boyut belirler.**
- Seed'e göre sıralama değişiyor (seed 42'de EffF birinci, 43'te ShuffleV2). Sapmalar 0,07–0,15.
- Hata galerisi: seed 42'de 94 test kesiminde (73 kart görüntüsünden) en az bir model yanıldı, 9'unda altısı da yanıldı.
- ms/FPS sütunu `cikti/benchmark.json`'daki pilde ön ölçümden; kesin hız ölçümünden sonra
  `analiz.py` yeniden çalıştırılmalı.
- Seed 43/44 modelleri (`cikti_s43/`, `cikti_s44/`, yalnızca ONNX) `v2-bilimsel` Release'inde.

## Yerel ortam (bu Mac: Apple M3, 8 çekirdek)

- Sanal ortam: `.venv` (uv, Python 3.12). Komutları `.venv/bin/python ...` ile çalıştır.
- Sürümler (16.11.2026): torch 2.15.0, torchvision 0.29.2, timm 1.0.31, onnx 1.23.2,
  onnxscript 0.7.2, onnxruntime 1.32.0, opencv 5.0.0.
- `DeepPCB/` ve `veri/` bu klasörde hazır.

## Yapılan düzeltmeler (16.11.2026)

- **ONNX:** Yeni torch, ağırlıkları ayrı bir `<model>.onnx.data` dosyasına yazıyordu.
  Bu yüzden boyut yanlış ölçülüyordu ve `.data` olmadan taşınan model açılmıyordu. Ayrıca
  opset 17'ye dönüşüm başarısızdı. `train.py` artık opset 18 kullanıyor, ağırlıkları tek
  `.onnx` dosyasında topluyor ve ONNX çıktısını PyTorch ile karşılaştırıyor. Fark varsa
  ya da aktarım başarısız olursa `!!! HATA` diye büyük harflerle yazıyor. Kaggle'da
  `onnxruntime` de kurulmalı.
- **benchmark.py:** cihaz adı artık gerçek işlemci adı (ör. "Apple M3, 8 çekirdek").
  onnxruntime sürümü de `benchmark.json`'a yazılıyor.

## Çalıştırma sırası

```bash
# 1) Veri (yerelde ya da Kaggle'da)
git clone https://github.com/tangsanli5201/DeepPCB.git
pip install pillow
python prepare_deeppcb.py --src DeepPCB/PCBData --out veri

# 2) Eğitim (Kaggle: GPU T4 + Internet açık)
pip install -q -U timm onnx onnxscript onnxruntime
python train.py --data veri --epochs 1 --only MobileNetV2   # önce hızlı deneme
python train.py --data veri                                 # tam eğitim (15 epoch)

# 3) Grad-CAM (eğitimin yapıldığı yerde)
python gradcam.py --data veri --dir cikti --per-class 2

# 4) Hız ölçümü ve demo (laptopta; cikti/ klasörü indirilmiş olmalı)
pip install onnxruntime opencv-python numpy
python benchmark.py --dir cikti
python demo.py --source veri/test

# 5) Final rapor (kesin hız ölçümünden sonra da aynı sıra)
.venv/bin/python analiz.py --dir cikti cikti_s43 cikti_s44 --data veri --haric 44000020
.venv/bin/python -m rapor.sekiller          # PyTorch + cikti/*.pt gerekir; --demo-yok, --gradcam-yok
typst compile --root . rapor/final/main.typ rapor/final/PCB_final_on_rapor.pdf
.venv/bin/python -m rapor.kontrol rapor/final/PCB_final_on_rapor.pdf
```

Demo tuşları: `1-6` model, `n`/boşluk sonraki görüntü, `b` tüm modelleri ölç, `q` çıkış.
Ana ekran tek pencere: solda kesim, ortada kusurun geldiği kart (kusur kutulu; `DeepPCB/PCBData`
gerekir, `--pcb`), sağda tahmin ve 6 model karşılaştırması. `p` önceki görüntü, `t` kartı şablonla
yan yana, `a` aynı kartta 6 model (ikisi de aç/kapa, aynı pencerede; açıkken otomatik ilerleme durur).
Kullanıcı ayrı ekran/mod istemedi (24.11.2026): her şey aynı pencerede, boyut sabit.
Kutular DeepPCB etiketlerinden gelir; model yalnızca sınıflandırır. `44000020` varsayılan hariç.
`--save kayit.mp4` ekranı kaydeder (sunum günü yedek).

## Veri hazırlama: bilinen sonuçlar

`prepare_deeppcb.py` (varsayılan ayarlar, seed 0) şu sayıları üretir; farklı çıkarsa bir şey ters gidiyordur:

| Küme | Görüntü | Kusur | copper | mousebite | open | pinhole | short | spur |
|---|---|---|---|---|---|---|---|---|
| train | 850 | 5.814 | 864 | 1.167 | 1.085 | 867 | 861 | 970 |
| val | 150 | 1.059 | 146 | 212 | 198 | 164 | 167 | 172 |
| test | 500 | 3.140 | 464 | 586 | 659 | 470 | 478 | 483 |

- DeepPCB biçimi: `PCBData/trainval.txt` ve `test.txt` satırları `görüntü etiket` çiftidir.
  Listede `XXXX.jpg` yazar ama dosya adı `XXXX_test.jpg`'dir (`_temp.jpg` hatasız şablondur).
  Etiket satırı: `x1 y1 x2 y2 tür` (1 open, 2 short, 3 mousebite, 4 spur, 5 copper, 6 pinhole).
- Kesim: kusuru ortalayan kare pencere, kenar = max(64, 1,6 × kutu kenarı), 224×224'e büyütülür.
- Ayrım: `test.txt` → test (dokunulmaz). `trainval.txt` görüntü düzeyinde %85 train / %15 val.

## Tasarım kararları (değiştirmeden önce kullanıcıya sor)

- **Aynı koşullar:** Tüm modeller aynı seed (42), epoch (15), batch (64), öğrenme oranı (1e-3,
  AdamW + OneCycle), aynı artırma ve aynı normalizasyonla eğitilir. Bir modele özel ayar yapılmaz;
  yapılırsa "aynı koşul" şartı bozulur. Koşullar `cikti/kosullar.json`'a yazılır.
- **Model seçimi val kümesiyle** yapılır; test kümesi her model için yalnızca bir kez ölçülür.
  Test sonucuna bakıp hiperparametre ayarlanmaz.
- **Artırma:** yatay/dikey çevirme ve 90° dönüşler. Renk artırma yok (görüntüler siyah-beyaz).
  Kod bunlara ek olarak `RandomResizedCrop(scale=0.8–1.0, ratio=0.9–1.1)` da uyguluyor.
  Tüm modellere aynı uygulanıyor. **Karar (16.11.2026): kalıyor, raporda belirtilecek.**
  Gerekçe: ölçek değişimi farklı büyüklükteki kusurlara dayanıklılık sağlar; kusur kesimde
  ortalandığı için kadrajdan çıkmaz; val/test'e uygulanmaz; tüm modellerde aynıdır.
- **Hız ölçümü** GPU'da değil demo laptopunun CPU'sunda, ONNX Runtime ile, tek görüntü ve
  sabit iş parçacığı sayısıyla yapılır. Raporda cihaz ve ayar belirtilir.
- **Grad-CAM** son özellik haritasından alınır (`timm`: `forward_features` / `forward_head`;
  ShuffleNetV2: `conv5` çıkışı). EfficientFormer'da çıktı (B, N, C) token dizisidir, kareye
  çevrilir.

## Bilinen riskler ve dikkat edilecekler

- `train.py` ve `gradcam.py` ilk çalıştırmada hata verebilir. Olası noktalar: `timm` sürümü
  (MobileNetV1/V4 için güncel sürüm gerekir), EfficientFormer'ın ONNX'e aktarımı,
  EfficientFormer'da `forward_features` çıktı biçimi.
- ONNX aktarımı bir modelde başarısız olursa eğitim devam eder; o model `benchmark.py` ve
  `demo.py`'de görünmez. Bu durumda düzeltilmeli, sessizce atlanmamalı.
- Doğruluklar büyük olasılıkla çok yüksek ve birbirine yakın çıkacak (görüntüler siyah-beyaz,
  kusurlar belirgin). Bu durumda karşılaştırmanın ağırlığı hız, boyut, sınıf bazlı hatalar ve
  karışıklık matrisine kayar. Sonuçları olduğundan farklı göstermeye çalışma.
- **Literatür:** DeepPCB yayınlarının çoğu tespit yapar ve mAP raporlar; bu projedeki kesilmiş
  kusur sınıflandırmasıyla birebir karşılaştırılamaz. Raporda bu fark açıkça yazılmalı.
- DeepPCB yalnızca araştırma amaçlı kullanılabilir (depo README'si).
- **Veri kalitesi bulgusu (16.11.2026):** DeepPCB test görüntüsü `group44000/44000/44000020_test.jpg`
  üzerine yeşil kutular ve sınıf adları çizilmiş (3001 kaynak görüntüden yalnızca bu; eğitim/val
  temiz, renk taramasıyla doğrulandı). Bu görüntüden 9 test kesimi çıkıyor; seed 42'de modeller
  bunlarda 30/54 hata yapıyor (V3-Large 9/9). **Karar:** ana tablo orijinal test kümesiyle kalır;
  ek olarak `analiz.py --haric 44000020` duyarlılık tablosu raporlanır ve bulgu raporda anlatılır.
- Hataların yoğunlaştığı grup `44000` (test kesimlerinin %12'si, hatalı görüntülerin %43'ü).
  Hata Grad-CAM'inde: bazı "short" etiketli kesimleri 6 model de %91–92 güvenle "copper" diyor
  (olası etiket hatası); kenara yakın kusurlarda kesim neredeyse boş ve modeller kararsız (%26–44).
- İkinci veri seti olarak DsPCBSD+ konuşuldu ama hoca onayında yalnızca DeepPCB geçti.
  Eklemeden önce kullanıcıya sor.

## Yapılacaklar

- [x] Veri setinin seçilmesi ve hocanın onayı
- [x] Veri hazırlama betiği (çalıştırıldı, doğrulandı)
- [x] Yerel ortam, DeepPCB indirme, `veri/` (sayılar tabloyla birebir aynı)
- [x] Mac'te mini alt kümeyle beş betiğin denenmesi ve ONNX düzeltmesi
- [x] `train.py` Kaggle'da hızlı deneme (MobileNetV2, 1 epoch; T4, torch 2.11, timm 1.0.31;
  cuda + AMP + ONNX sorunsuz). Not defteri: `kaggle/pcb_egitim.ipynb`, veri: `kaggle/pcb_veri.zip`
- [x] Altı modelin tam eğitimi (16.11.2026, Kaggle T4; altısında da ONNX sorunsuz).
  Test Acc / Macro-F1: V1 98,89/98,87 · V2 98,76/98,74 · V3-L 98,54/98,56 ·
  V4-Conv-S 98,98/98,96 · ShuffleNetV2 99,01/99,01 · EfficientFormer-L1 99,11/99,14.
  En zayıf sınıf çoğu modelde `short` (recall 0,969–0,990). Test bir kez ölçüldü; bu
  sonuçlara bakıp hiperparametre değiştirilmeyecek.
- [x] Grad-CAM ızgarası (`cikti/gradcam.png`, 12 örnek × 6 model; hepsi doğru, odak kusurda).
  Olasılıkların ~%91–93'te toplanması label smoothing (0,1) yüzündendir, belirsizlik değildir.
  Izgarada yanlış sınıflanan örnek yok; raporda bir de hatalı örnek ızgarası faydalı olur.
- [x] Karışıklık matrisleri incelendi. Toplam hata: EffFormer 28, ShuffleV2 31, V4 32, V1 35,
  V2 39, V3-L 46. En sık karışıklıklar: mousebite↔open (24+18, 6 model toplamı),
  short→pinhole (20), short→open (17), spur→short (19).
- [~] `benchmark.py` ön ölçüm (M3, 4 thread, 200 tekrar, PİLDE, Safari açık; iki koşu arası
  %4–12 fark, sıralama aynı): ShuffleV2 ~1,6 ms · V4-S ~2,1 · V2 ~3,0 · V3-L ~3,5 ·
  V1 ~4,3 · EffFormer ~11,6 ms. Rapor için: adaptör takılı, diğer uygulamalar kapalı,
  3 koşu yapılıp medyanı alınacak.
- [x] Canlı demonun denenmesi (16.11.2026, çalıştı). Yedek video kaydedilmeyecek; sunumda
  yalnızca canlı demo gösterilecek (ekip kararı).
- [x] Literatür taraması ve karşılaştırma tablosu (08.12.2026):
  `reports/DeepPCB literatür karşılaştırması.md` (Türkçe, 5 tablo, 50 kaynak), kaynaklı ham notlar
  `research_notes/DeepPCB literatür karşılaştırması/`. Özet: DeepPCB literatürü çoğunlukla tespit
  (mAP@0.5 %96–99,3); resmi görüntü düzeyi ayrımla kesim sınıflandırması yapan hakemli yayın
  bulunamadı; en yakını hakemsiz bir GitHub projesi (MobileNetV2 %98,83). Rapora geçmeden önce:
  ShuffleNetV2/MobileNetV4/EfficientFormer yayın yerleri doğrulanmalı; † ‡ § işaretli sayılar
  dikkatle kullanılmalı; gecikmeler kesin ölçümle güncellenmeli.
- [x] Final ön rapor hazır (`rapor/final/PCB_final_on_rapor.pdf`, 08.12.2026); hocanın dönüşü bekleniyor.
  Kesin hız ölçümünden sonra "Çalıştırma sırası" 5. adım yeniden çalıştırılmalı (tablolar, Şekil 4 ve demo
  altyazılarındaki sayılar `sayilar.json`/`demo.json`'dan gelir). Elle güncellenmesi gerekenler:
  - Ölçüm koşulu metni: `rapor/final/ortak.typ` `hiz-notu` ("ön ölçüm: Apple M3, pilde") ve onunla aynı
    `rapor/sekiller.py` `HIZ_NOTU` (Şekil 4 ekseni); bütün altyazılar ve Özet/Sonuç cümleleri bunları kullanır.
  - §3.6 (`03_yontem.typ`, Hız ölçüm protokolü): "ön ölçüm" paragrafı (dizüstü, pil, başka uygulamalar açık,
    iki koşu arası %4–12 fark, "kesin ölçüm ... yapılacaktır").
  - §4.4 (`04_sonuclar.typ`, Hız ve boyut): "MobileNetV4-Conv-S, MobileNetV2'den ... daha kısa sürede",
    "MobileNetV1 ise MobileNetV3-Large'dan ... daha yavaş" ve "V1, V2, V3-L, V4-S'nin her biri
    ShuffleNetV2'den hem daha yavaş hem de daha az doğrudur" cümleleri.
  - §5.1–5.2 (`05_tartisma.typ`): ShuffleNetV2/MobileNetV4-Conv-S önerisi, "V4-S < V2 < V1" sırası,
    MobileNetV1–V3-L ve V3-L–V2 yorumları; "Apple M3 de bir ARM işlemci" cümlesi demo bilgisayarı x86 ise yanlış olur.
  - "ön ölçüm" / "şimdilik ön ölçüm" ifadeleri (Giriş, §4.4, §5.5, §7) ve tablo yıldızı (`onolcum`).
- [ ] Sunum

## Tahmini süre

| Aşama | Süre |
|---|---|
| Kurulum, veri hazırlama, hızlı deneme ve hata giderme | 0,5–1 gün |
| Altı modelin tam eğitimi (Kaggle T4; veri küçük, hesap süresi tahminen 1 saatin altında) | 0,5 gün |
| Grad-CAM, hız ölçümü, demo denemesi | 0,5–1 gün |
| Literatür taraması ve karşılaştırma | 1–2 gün |
| Rapor ve sunum hazırlığı | 2–3 gün |
| **Toplam** | **yaklaşık 5–7 iş günü** (üç kişi paralel çalışırsa 3–4 gün) |

Süreler tahmindir; eğitim henüz hiç çalıştırılmadı.

## Diğer bağlam

Aynı ekip bu modeller hakkında 20 dakikalık bir sunum da hazırladı (MobileNet V1–V4, ShuffleNet,
EfficientFormer, gömülü sistemler, gerçek zamanlı görüntü işleme). Proje sunumdan ayrı
değerlendirilir; kullanıcının geçmişi React Native / JavaScript, PyTorch'ta yeni.
