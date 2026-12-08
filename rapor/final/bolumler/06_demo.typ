#import "../ortak.typ": *

= Canlı Demo <sec-demo>

Sonuçları canlı göstermek için `demo.py` programı hazırlanmıştır. Program altı modelin seed 42
sürümlerini fp32 ONNX biçiminde yükler ve dizüstü bilgisayarın CPU’sunda ONNX Runtime ile
#S.threads iş parçacığıyla çalıştırır; GPU gerektirmez. Her şey 1280×720 boyutunda tek bir pencerede
gösterilir; ana ekran @fig-demo-ana içinde görülmektedir.

#figure(image("/rapor/final/sekiller/demo_ana.png", width: 100%), caption: [Ana ekran. Solda modelin
gördüğü kesim, ortada kesimin geldiği kart: gösterilen kusur kalın, diğer kusurlar ince gri kutuyla
işaretlidir; kalın kutunun kırmızı olması tahminin yanlış olduğunu gösterir. Sağ üstte seçili modelin
(ShuffleNetV2) tahmini: `copper` %92, `mousebite` %2, `short` %2; gerçek sınıf `short`. "ms", modelin bu
kesimdeki son çalıştırmalarının medyan süresidir (yalnızca model); "toplam FPS" ön işleme ve çizimi de
içerir. Sağ altta altı modelin karşılaştırması: "Top-1 (test)" seed 42 modellerinin eğitim sırasında
ölçülen test doğruluğudur (tek koşu, @tab-dogruluk içindeki üç seed ortalaması değil), "ms" aynı kesimdeki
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
(solda) ve hatasız şablonu (sağda). Soldaki kutularda seçili modelin (ShuffleNetV2) yedi kusur için
tahmini yazılıdır (yeşil doğru, kırmızı yanlış); şablonda aynı konumlar gri kutuludur. Alt satırdaki
11,3 ms, modelin kartın 7 kesiminde birer kez çalışmasının toplam süresidir (kesim başına 1,6 ms;
ön ölçüm).]) <fig-demo-sablon>

#figure(image("/rapor/final/sekiller/demo_alti.png", width: 76%), caption: [`a` tuşu: aynı kartta
altı modelin tahminleri (yeşil kutu doğru, kırmızı yanlış). Altı model de yedi kusurun altısını doğru
sınıflar; hepsinin yanıldığı kusur, `copper` denen `short` etiketli kesimdir. Model adının altındaki
süre, kartın 7 kesiminin toplam model çalışma süresidir (ör. ShuffleNetV2 11,3 ms, EfficientFormer-L1
89,8 ms; ön ölçüm).]) <fig-demo-alti>
