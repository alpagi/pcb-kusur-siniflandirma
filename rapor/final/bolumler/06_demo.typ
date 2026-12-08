#import "../ortak.typ": *

= Canlı Demo <sec-demo>

Sonuçları canlı göstermek için `demo.py` programı hazırlanmıştır. Program altı modelin seed 42
sürümlerini fp32 ONNX biçiminde yükler ve dizüstü bilgisayarın CPU’sunda ONNX Runtime ile
#S.threads iş parçacığıyla çalıştırır; GPU gerektirmez. Her şey 1280×720 boyutunda tek bir pencerede
gösterilir; ana ekran @fig-demo-ana içinde görülmektedir.

#figure(image("/rapor/final/sekiller/demo_ana.png", width: 100%), caption: [Ana ekran. Solda modelin
gördüğü kesim, ortada kaynak kart (gösterilen kusur kalın, diğerleri ince gri kutulu; kırmızı kutu:
yanlış tahmin). Sağ üstte seçili modelin
(ShuffleNetV2) tahmini: `copper` %92, `mousebite` %2, `short` %2; gerçek sınıf `short`. "ms": son çalıştırmaların
medyanı (yalnızca model); "toplam FPS" ön işleme ve çizimi de içerir. Sağ altta altı modelin karşılaştırması: "Top-1 (test)" seed 42 modellerinin eğitim betiğinin
sonunda PyTorch ile bir kez ölçülen test doğruluğudur (tek koşu, @tab-dogruluk içindeki üç seed
ortalaması değil), "ms" aynı kesimdeki
medyan süredir (`b` tuşu). Süreler ön ölçümdür (Apple M3, pilde).]) <fig-demo-ana>

Test kümesindeki kesimler sabit bir karışık sırayla, her biri varsayılan olarak 2 saniye ekranda
kalacak biçimde gelir ve seçili model her kesimi canlı olarak sınıflandırır. Tuşlar şunlardır: `1–6`
model seçimi, `n` (ya da boşluk) ve `p` sonraki ve önceki kesim, `b` altı modeli aynı kesimde
çalıştırıp karşılaştırma tablosunu doldurma, `t` kartı hatasız şablonuyla yan yana gösterme
(@fig-demo-sablon), `a` aynı kartta altı modelin tahminlerini gösterme (@fig-demo-alti), `q` çıkış.
Kart görünümlerinde karttaki bütün kusurlar `prepare_deeppcb.py` ile aynı kurallarla yeniden kesilir;
bu kesimlerin test kümesindekilerle piksel piksel aynı olduğu denetlenmiştir. Kutular DeepPCB
etiketlerinden gelir: model kusuru bulmaz, yalnızca kendisine verilen kesimi sınıflandırır. Üzerine
çizim yapılmış 44000020 kartı varsayılan olarak gösterilmez.

Ekran görüntüleri demonun kendi çizim koduyla üretilmiştir; arayüzde OpenCV yazı tipi kullanıldığı
için Türkçe karakter yoktur ve ondalık ayırıcı noktadır. Gösterilen kesim (`12100157_01`) bilinçli
olarak zor bir örnektir: etiketi `short` olduğu hâlde altı model de `copper` der; bu kesim
@fig-gradcam-hata içinde de yer alır ve olası bir etiket hatası olarak @sec-tartisma içinde
tartışılmaktadır. Demo geliştirme bilgisayarında denenmiştir; sunumun yapılacağı bilgisayarda henüz
denenmemiştir.

#figure(image("/rapor/final/sekiller/demo_sablon.png", width: 76%), caption: [`t` tuşu: kusurlu kart
ve hatasız şablonu. Soldaki kutularda seçili modelin (#D.secili) tahmini (yeşil doğru, kırmızı
yanlış), şablonda aynı konumlar gri. Alttaki #D.modeller.at(D.secili).toplam_ms ms, kartın #D.kesim
kesiminde birer çalıştırmanın toplamıdır (kesim başına #D.modeller.at(D.secili).kesim_ms ms; ön
ölçüm: Apple M3, pilde).]) <fig-demo-sablon>

#figure(image("/rapor/final/sekiller/demo_alti.png", width: 76%), caption: [`a` tuşu: aynı kartta
altı modelin tahminleri (yeşil doğru, kırmızı yanlış). #{
  let d = D.modeller.values().map(m => m.dogru)
  if d.all(x => x == d.first()) [Her model #D.kesim kusurun #d.first() tanesini doğru sınıflar;]
  else [Doğru sınıflanan kusur sayısı modele göre #calc.min(..d)–#calc.max(..d) arasındadır;]
} hepsi `copper` denen `short` etiketli kesimde yanılır. Süreler kartın #D.kesim kesiminin toplamıdır
(ör. ShuffleNetV2 #D.modeller.at("ShuffleNetV2").toplam_ms ms, EfficientFormer-L1
#D.modeller.at("EfficientFormer-L1").toplam_ms ms; ön ölçüm: Apple M3, pilde).]) <fig-demo-alti>
