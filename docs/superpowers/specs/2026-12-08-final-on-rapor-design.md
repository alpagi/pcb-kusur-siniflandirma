# Final ön rapor: tasarım

Tarih: 08.12.2026 · Durum: kullanıcı onayladı (bölüm bölüm)

## Amaç

Hocaya teslim edilecek **final ön rapor**. Hoca bu rapor üzerinden eksikleri söyleyecek ve
24.11.2026 ara durum raporundaki 6 soruya (görev tanımı, literatür, 44000020, hız ölçümü,
ek çalışmalar, rapor biçimi) yanıt verecek. Hoca henüz yanıt vermedi; rapor ara rapordaki
yaklaşımlarla yazılır, yanıt gelince güncellenir.

- Biçim: PDF (ara rapor gibi). Kaynak: **Typst**.
- Kapsam: tam akademik rapor, yaklaşık 15 sayfa + ekler.
- Dil: sade, akademik Türkçe. Taslağın tamamını Claude yazar; ekip `.typ` dosyalarını düzeltebilir.
- Kapak: Grup 4 — Beray Tezcan, Yusuf Görkem Kızılay, Alperen Ağırman. Ders/hoca adı yok.

## Bölümler

Kapak: "Altı Hafif Mimarinin PCB Kusur Sınıflandırmasında Aynı Koşullarda Karşılaştırılması",
alt başlık "Final Ön Rapor", ekip, tarih.

**Özet** (~200 sözcük) + anahtar kelimeler.

1. **Giriş:** PCB muayenesi, gerçek zamanlı/gömülü ihtiyaç; görev tanımı (model kusuru
   bulmaz, etiket kutusundan kesilmiş kusurun türünü söyler); katkılar, hocanın 6 isteğiyle eşleşik.
2. **Literatür:** `reports/DeepPCB literatür karşılaştırması.md`'nin yoğun hali. DeepPCB tespit
   çalışmaları (kısa tablo), kesim sınıflandırması çalışmaları, 6 mimarinin tanıtımı
   (ImageNet top-1 / parametre tablosu, kullanılan ağırlık etiketleriyle), karşılaştırılabilirlik.
3. **Veri ve yöntem:** DeepPCB; kesim yöntemi (kenar = max(64, 1,6 × kutu kenarı), 224×224);
   her sınıftan örnek kesimler (yeni şekil); küme sayıları tablosu; görüntü düzeyi ayrım ve
   sızıntının önlenmesi; eğitim koşulları (`cikti/kosullar.json` + `train.py`'deki sabitler:
   AdamW + OneCycle, label smoothing 0,1, artırmalar); RandomResizedCrop kararı ve gerekçesi;
   metrikler, 3 seed, kesin McNemar + Holm; hız ölçüm protokolü; Grad-CAM yöntemi.
4. **Sonuçlar:** ana tablo (3 seed ort. ± sapma); sınıf bazında recall (3 seed ortalaması,
   `cikti/`, `cikti_s43/`, `cikti_s44/` içindeki `tahminler.csv`'den; `sekiller.py` bunu
   `rapor/final/veri/sayilar.json`'a yazar, Typst okur); altı modelin toplam
   karışıklık matrisi (yeni şekil); McNemar (`analiz/mcnemar.png`); hız/boyut tablosu +
   doğruluk–gecikme grafiği (yeni şekil); Grad-CAM (`cikti/gradcam.png`,
   `analiz/gradcam_hatalar.png`).
5. **Tartışma:** farklar tutarlı biçimde anlamlı değil → seçim hız ve boyutla; FLOPs ile
   gerçek CPU gecikmesi; hata analizi (44000 grubu, olası etiket hataları, kenar kusurları);
   44000020 bulgusu + duyarlılık tablosu (`analiz/ana_tablo_haric.csv`); bizim sonuçlar
   literatürün yanında (karşılaştırma tablosu).
6. **Canlı demo:** üç şekil — ana ekran; şablonla yan yana (`t`); 6 model (`a`). Altyazılar
   görünümü açan tuşu ve gösterdiğini anlatır. Görüntüler `demo.py --gorunum ana|sablon|alti`
   ile, demonun kendi çizim koduyla üretilir.
7. **Sınırlılıklar ve sonraki adımlar:** GT kutuları hazır; tek veri seti; hız ön ölçüm;
   INT8 ve sağlamlık testi planlı.
8. **Sonuç.**
9. **Görüşünüzü almak istediğimiz konular:** ara rapordaki 6 soru, literatürden sonra güncel.

**Kaynakça:** literatür raporundaki 50 kaynaktan metinde atıf yapılan ~25–30'u.

**Ekler:** A hata galerisi (`analiz/hata_galerisi.png`); B model bazında karışıklık matrisleri
(`cikti/cm_*.png`); C çalıştırma komutları ve repo.

## Dosya düzeni

```
rapor/
  sekiller.py              # yeni şekilleri üretir (tek komut)
  kontrol.py               # PDF metnindeki sayıları CSV ile karşılaştırır
  final/
    main.typ               # sayfa ayarı, kapak, özet, bölümleri içe alır
    bolumler/01_giris.typ … 09_sorular.typ
    kaynaklar.bib
    sekiller/              # sekiller.py çıktıları (PNG)
    PCB_final_on_rapor.pdf
tests/test_sekiller.py
```

- Var olan şekiller kopyalanmaz; Typst `--root` proje klasörü olarak derlenir ve
  `analiz/`, `cikti/` dosyalarını doğrudan okur.
- Tablolar elle yazılmaz: `rapor/sekiller.py` `analiz/ana_tablo.csv`, `analiz/ana_tablo_haric.csv`,
  `analiz/mcnemar*.csv`, `cikti/benchmark.json`, `cikti/kosullar.json` ve `veri/` sayılarını okuyup
  Türkçe ondalık virgülle biçimlenmiş `rapor/final/veri/sayilar.json` yazar (tek, testli Python
  biçimleme fonksiyonu); Typst yalnızca bu JSON'u okur.
- Metinde geçen ve tablodan türeyen sayılar (ör. "~7 kat daha hızlı") da mümkün olduğunca
  aynı dosyalardan hesaplanır.
- Derleme: `typst compile --root . rapor/final/main.typ rapor/final/PCB_final_on_rapor.pdf`
- Kesin hız ölçümünden sonra: `analiz.py` → `rapor/sekiller.py` → `typst compile`.
  Komutlar CLAUDE.md'ye yazılır.
- Git'e: `.typ`, `.bib`, `sekiller.py`, `kontrol.py`, üretilen şekiller, PDF.

## Yeni şekiller (`rapor/sekiller.py`)

1. **Toplam karışıklık matrisi:** `cikti/tahminler.csv` (seed 42, 6 model × 3.140); köşegen
   gri, renk yalnızca hatalar (ara rapordaki Şekil 1 gibi).
2. **Örnek kesimler:** `veri/test/<sınıf>/`'tan her sınıf için birkaç kesim, sabit seçim
   (tekrarlanabilir).
3. **Doğruluk–gecikme grafiği:** `analiz/ana_tablo.csv` (acc ± std, ms); "ön ölçüm" notu.
4. **Demo ekranları (3):** `demo.py`/`kart.py`'nin çizim fonksiyonlarıyla, pencere açmadan.

## Doğrulama

- `tests/test_sekiller.py`: toplam matrisin toplamı 6 × 3.140; Türkçe sayı biçimi; örnek
  seçiminin sabitliği.
- `rapor/kontrol.py`: PDF metnini (`pypdf`) çıkarır; ana tablodaki her modelin acc ± std
  değerinin raporda Türkçe biçimiyle geçtiğini denetler.
- Her derlemeden sonra tüm sayfalar resme çevrilip gözle denetlenir (taşma, boş sayfa,
  okunmayan şekil, numaralandırma).
- Literatür sayılarının her biri `research_notes/` içindeki kaynağa dayanır; † (yalnızca özet/
  arama parçası), ‡ (hakemsiz), § (kaynak kendi içinde tutarsız) işaretleri korunur.
- Kaynakçadan önce yayın yerleri doğrulanır: ShuffleNetV2 (ECCV 2018), MobileNetV4
  (ECCV 2024), EfficientFormer (NeurIPS 2022).

## Dürüstlük kuralları

- Hız değerleri her yerde "ön ölçüm (pilde, Apple M3)" diye işaretlenir.
- 44000020 ana tabloda kalır; hariç tutulmuş hali ayrı duyarlılık tablosu.
- Tespit mAP'i ile sınıflandırma doğruluğu birebir karşılaştırılmaz; fark açıkça yazılır.
- Abartılı ifade yok; sonuçlar olduğundan iyi gösterilmez.

## Kurulum

- `brew install typst`
- `.venv/bin/python -m pip install pypdf` (requirements dosyalarına eklenir)
- `matplotlib` (3.11.2) `.venv`'de kurulu; başka paket gerekirse eklenir ve
  requirements'a yazılır.

## Kapsam dışı

- Ders/hoca adı, Word/Google Docs sürümü.
- Kesin hız ölçümü, INT8, sağlamlık testi (diğer PC'de; rapor yalnızca planı anlatır).
- Proje sunumu (ayrı iş).
