#import "../ortak.typ": *

= Hata galerisi <ek-galeri>

Seed 42’de #binlik(S.kume.test.toplam) test kesiminin 94’ünde en az bir model yanılmıştır. Aşağıdaki
galeri, bunlardan en çok modelin yanıldığı 24 kesimi gösterir; sıralama yanılan model sayısına, eşitlikte
sınıf ve kesim adına göredir. Kesimler @sec-tartisma içinde yorumlanmaktadır.

#figure(image("/rapor/final/sekiller/hata_galerisi.png", width: 100%), caption: [Seed 42’de en çok
modelin yanıldığı 24 test kesimi. Her kesimin üstünde kesim adı (kart numarası ve kusur sırası), gerçek
sınıf ve yanılan model sayısı; altında yanılan modellerin tahmini yazılıdır ("hepsi": altı model de
aynı yanlış sınıfı seçmiştir). Adı 44000020 ile başlayan dört kesim, üzerine yeşil kutu ve sınıf adı
çizilmiş kaynak görüntüden gelir. Model kısaltmaları @fig-mcnemar ile aynıdır.]) <fig-hata-galerisi>

#pagebreak()

= Model bazında karışıklık matrisleri <ek-karisiklik>

Aşağıdaki matrisler @fig-karisiklik ile aynı tahminlerden (seed 42, fp32 ONNX) üretilmiştir; panel
başlıklarındaki hata sayılarının toplamı o şekildeki 215 hatadır.

#figure(image("/rapor/final/sekiller/karisiklik_modeller.png", width: 92%), caption: [Seed 42
modellerinin test kümesindeki karışıklık matrisleri (her biri #binlik(S.kume.test.toplam) kesim).
Satırlar gerçek, sütunlar tahmin edilen sınıftır. Köşegen (doğru) gri; renk yalnızca hataları gösterir
ve altı panelde aynı ölçektedir.]) <fig-karisiklik-modeller>

= Çalıştırma komutları ve depo <ek-komutlar>

Kod, `pcb-kusur-siniflandirma` adlı gizli bir GitHub deposundadır. Tam kart modunu ve literatür
taramasını içeren son etiketli sürüm `v3-kart-literatur`’dur; önceki sürümler `v1-temel` (seed 42 ile
ilk tam eğitim) ve `v2-bilimsel` (üç seed, McNemar, hata galerisi) etiketleriyle işaretlidir. Eğitilmiş
modeller deponun GitHub Release sayfasındadır: `v1-temel` altında seed 42 modelleri
(`cikti_v1_seed42.zip`), `v2-bilimsel` altında seed 43 ve 44 modelleri (`cikti_seeds_43_44.zip`).
DeepPCB ve kesimler depoya konmaz; kesimler `prepare_deeppcb.py` ile birebir yeniden üretilir. Komutlar
proje kökünden çalıştırılır:

#{
  set text(size: 8.5pt)
  set par(justify: false)
  ```bash
  # 1) Veri: kesimleri üret (veri/train|val|test/<sınıf>/)
  git clone https://github.com/tangsanli5201/DeepPCB.git
  python prepare_deeppcb.py --src DeepPCB/PCBData --out veri
  # 2) Eğitim (Kaggle, GPU T4): altı model, 15 epoch, her seed ayrı klasöre
  pip install -q -U timm onnx onnxscript onnxruntime
  python train.py --data veri --seed 42 --out cikti
  python train.py --data veri --seed 43 --out cikti_s43
  python train.py --data veri --seed 44 --out cikti_s44
  # 3) Değerlendirme ve analiz (CPU, onnxruntime): üç seed, McNemar, 44000020 hariç tablo
  python evaluate.py --dir cikti cikti_s43 cikti_s44 --data veri
  python analiz.py --dir cikti cikti_s43 cikti_s44 --data veri --haric 44000020
  # 4) Grad-CAM, hız ölçümü ve canlı demo
  python gradcam.py --data veri --dir cikti --per-class 2
  python benchmark.py --dir cikti
  python demo.py --source veri/test        # kartlar için DeepPCB/PCBData gerekir (--pcb)
  # 5) Rapor: şekiller, sayilar.json, demo.json (PyTorch, cikti/*.pt; --gradcam-yok, --demo-yok)
  .venv/bin/python -m rapor.sekiller
  typst compile --root . rapor/final/main.typ rapor/final/PCB_final_on_rapor.pdf
  .venv/bin/python -m rapor.kontrol rapor/final/PCB_final_on_rapor.pdf
  ```
}
