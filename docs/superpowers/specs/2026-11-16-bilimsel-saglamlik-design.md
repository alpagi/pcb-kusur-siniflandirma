# Alt proje 1: Değerlendirme modülü ve bilimsel sağlamlık

Tarih: 16.11.2026 · Dal: `ek-ozellikler` · Temel: `v1-temel`

## Amaç

Altı modelin test doğrulukları %98,5–99,1 aralığında. Sonuçlar tek seed'e (42) dayanıyor.
Bu alt proje, raporun ana iddiasını ("doğruluk farkları küçük; karşılaştırmanın ağırlığı hız
ve boyutta") istatistikle destekler. Ayrıca modellerin nerede ve neden yanıldığını gösterir.

Dört ek özelliğin ilkidir. Sıradakiler: (2) INT8 nicemleme, (3) bozulmalara karşı sağlamlık
testi, (4) demoda tam kart modu. Bu alt projedeki `evaluate.py` 2 ve 3 için ortak temeldir.

## Kapsam dışı

- Bozulmalar (gürültü, bulanıklık) ve INT8: kendi alt projelerinde eklenecek.
- Hiperparametre değişikliği: yok. Eğitim koşulları `v1-temel` ile aynıdır, yalnızca seed değişir.
- Literatür karşılaştırması: ayrı iş.

## Kurallarla uyum (CLAUDE.md)

- **Aynı koşullar:** Ek seed'ler (43, 44) dışında her ayar aynı (`kosullar.json` ile doğrulanır).
- **Model seçimi val ile:** `train.py` değişmez; en iyi epoch yine val doğruluğuyla seçilir.
- **Test bir kez:** Test sonuçlarına bakılarak hiçbir ayar değiştirilmez. Bu alt projedeki
  ölçümler raporlama ve analiz içindir, model seçimi için değildir.

## Bileşenler

### 1. `evaluate.py` (yeni; Mac CPU; onnxruntime + Pillow + numpy)

Ne yapar: Bir `cikti` klasöründeki her `.onnx` modelini test kümesinin tüm görüntülerinde
çalıştırır ve her görüntünün tahminini kaydeder.

- Girdi: `--dir cikti` (bir ya da daha fazla klasör), `--data veri`.
- Ön işleme `train.py`'deki `test_transform` ile birebir aynıdır: Pillow ile RGB, 224×224'e
  yeniden boyutlandırma (görüntüler zaten 224), `/255`, ImageNet ortalama ve sapmasıyla
  normalizasyon, CHW düzeni.
- Sınıf sırası `cikti/classes.txt`'ten okunur. Gerçek etiket klasör adından gelir.
- Modeller sabit `1×3×224×224` girişle aktarıldığı için görüntüler tek tek çalıştırılır.
- Çıktı: `<dir>/tahminler.csv`. Sütunlar: `dosya, gercek, model, tahmin, olasilik`.
  `dosya`, `veri/` köküne göreli yoldur (ör. `test/open/00041000_03.png`).
- **Kendini doğrulama:** Her model için hesaplanan doğruluk, `results.json`'daki doğrulukla
  karşılaştırılır. Kaggle testi GPU'da fp16 (AMP) ile yaptı, burada fp32 kullanılıyor. Bu
  yüzden birkaç sınırdaki örnek değişebilir. Fark 0,1 puandan büyükse betik büyük harfle
  uyarır ve sıfırdan farklı çıkış koduyla biter.
- Arayüz, ileride bir dönüşüm (bozulma) ve farklı model dosyası (INT8) alabilecek biçimde
  kurulur: `degerlendir(model_yolu, dosyalar, siniflar) -> tahminler`. Bu alt projede yalnızca
  dönüşümsüz FP32 kullanılır.

**Tutarlılık kararı:** Genişletilmiş analizlerin tamamı ve ana tablo, `evaluate.py`'nin fp32
sonuçlarından hesaplanır. Böylece tüm sayılar tek kaynaktan gelir.

### 2. Kaggle'da iki ek seed

- `kaggle/pcb_egitim.ipynb`'ye bir bölüm eklenir:
  `!python train.py --data {VERI} --out cikti_s43 --seed 43` ve aynısı 44 için.
- Her biri T4'te yaklaşık 25 dakika sürer.
- İndirme hücresi bu klasörleri yalnızca `.onnx`, `.json` ve `classes.txt` ile zip'ler
  (`.pt` gerekmez; Grad-CAM yalnızca seed 42 modelleriyle yapılır).
- Yerelde klasör adları: `cikti` (seed 42), `cikti_s43`, `cikti_s44`.
- Alt proje bitince `ek-ozellikler` → `main` birleştirilir, `v2-bilimsel` etiketi konur ve
  seed 43/44 modelleri bu sürümün Release'ine zip olarak eklenir.

### 3. `analiz.py` (yeni; Mac; numpy + matplotlib + Pillow)

Girdi: üç klasörün `tahminler.csv` dosyaları ve seed 42'nin `results.json` / `benchmark.json`
dosyaları. Çıktılar `analiz/` klasörüne yazılır.

**a) Ana tablo** — `analiz/ana_tablo.csv` ve ekrana Markdown tablo
- Her model için Accuracy, Macro-Precision, Macro-Recall, Macro-F1: 3 seed üzerinden
  ortalama ± örneklem standart sapması (n−1).
- Ek sütunlar (seed 42): parametre (M), ONNX boyutu (MB), ms (medyan), FPS.
- `benchmark.json` yoksa hız sütunları boş kalır ve uyarı yazılır.

**b) McNemar testi** — `analiz/mcnemar.csv`, `analiz/mcnemar.png`
- 15 model çifti. Her çift için b = A doğru/B yanlış, c = A yanlış/B doğru.
- Kesin (binom) McNemar testi: p = min(1, 2 · P(X ≤ min(b, c))), X ~ Binom(b + c, 0,5).
  `math.comb` ile hesaplanır; ek kütüphane gerekmez.
- Her seed için ayrı hesaplanır. Her seed içinde 15 p-değerine Holm düzeltmesi uygulanır.
- CSV sütunları: `model_a, model_b, b_s42, c_s42, p_s42, p_holm_s42, ...(s43, s44),
  anlamli_seed_sayisi` (Holm sonrası p < 0,05 olan seed sayısı, 0–3).
- Görsel: seed 42 için Holm-düzeltilmiş p-değerlerinin 6×6 ısı haritası.

**c) Hata galerisi** — `analiz/hata_galerisi.png`, `analiz/hatalar_s42.csv`
- Seed 42'de en az bir modelin yanıldığı test görüntüleri.
- Kaç modelin yanıldığına göre azalan sırada (eşitlikte dosya adına göre).
- Izgarada ilk 24 görüntü: üstte gerçek sınıf ve yanılan model sayısı, altta yanılan
  modellerin kısa adı ve tahmini.
- CSV: tüm hatalı görüntüler; `dosya, gercek, yanilan_sayisi, <model>_tahmin...`.
- Ekrana: "6 modelin hepsinin yanıldığı görüntü sayısı" ve bu görüntülerin listesi
  (olası etiket hatası adayları; raporda yorumlanır, veriden çıkarılmaz).

### 4. `gradcam.py`: `--files` seçeneği

- `--files` verilirse rastgele örnek yerine bu dosyalar kullanılır. Gerçek sınıf, dosyanın
  klasör adından alınır.
- `--out` ile çıktı dosya adı seçilir (varsayılan `gradcam.png`; mevcut davranış korunur).
- Kullanım: `hatalar_s42.csv`'deki en zor 8 görüntüyle `analiz/gradcam_hatalar.png`.

## Veri akışı

```
cikti/, cikti_s43/, cikti_s44/  (ONNX + results.json)
        │  evaluate.py
        ▼
<her klasör>/tahminler.csv
        │  analiz.py   (+ cikti/benchmark.json)
        ▼
analiz/ana_tablo.csv · mcnemar.csv/.png · hata_galerisi.png · hatalar_s42.csv
        │  gradcam.py --files (en zor 8 hata, seed 42 .pt modelleri)
        ▼
analiz/gradcam_hatalar.png
```

## Hata yönetimi

- Eksik `.onnx`, eksik `classes.txt` ya da sınıf sırası uyuşmazlığı: betik durur ve nedenini
  yazar. Sessizce atlama yok.
- Bir klasörde 6 modelden biri eksikse `analiz.py` o modeli tabloya koymaz ve büyük harfle
  uyarır.
- `evaluate.py` doğruluk farkı > 0,1 puan: uyarı ve sıfırdan farklı çıkış kodu.

## Test

1. `evaluate.py`'yi mini deneme klasörüyle çalıştır. Doğruluk `results.json` ile aynı mı?
2. Seed 42 (`cikti/`): altı modelin doğruluğu `results.json`'dan en çok 0,1 puan farklı mı?
3. McNemar fonksiyonu: elle hesaplanabilen örnekler. b=0, c=0 → p=1. b=0, c=6 → p=2·0,5⁶=0,03125.
   b=5, c=5 → p=1.
4. Holm düzeltmesi: bilinen küçük bir p-değeri listesiyle karşılaştırma.
5. Ana tablo: seed 42 sütunu tek başına hesaplandığında `evaluate.py` doğruluklarıyla aynı mı?

## Çıktıların rapordaki yeri

- Ana sonuç tablosu: ortalama ± sapma + hız ve boyut.
- "Farklar anlamlı mı?" paragrafı: McNemar tablosu ve ısı haritası.
- Hata analizi: hata galerisi + hatalı örneklerin Grad-CAM'i + ortak hatalar.

## Tahmini süre

- Mac tarafı (evaluate, analiz, gradcam değişikliği, testler): bir çalışma oturumu.
- Kaggle: yaklaşık 1 saat GPU (bekleme).
