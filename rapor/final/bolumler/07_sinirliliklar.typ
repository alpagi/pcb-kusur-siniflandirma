#import "../ortak.typ": *

= Sınırlılıklar ve Sonraki Adımlar <sec-sinirliliklar>

Sonuçlar aşağıdaki sınırlılıklarla birlikte okunmalıdır. İlk olarak kusur kutuları etiketlerden hazır
alınmıştır; yerelleştirme yapılmamıştır. Gerçek bir muayene hattında kusurun yerini önce bir tespit
modelinin ya da şablon farkının bulması gerekir ve sonuçlarımız bu adımın hatasız olduğunu varsayar.
İkincisi yalnızca tek bir veri seti kullanılmıştır. DeepPCB görüntüleri ikili ve hizalıdır, kusurların
büyük bölümü de elle eklenmiş yapay kusurlardır @deeppcb_repo; doğruluğun tavana yakın olması kısmen
bundandır. Sonuçların gerçek fabrika AOI görüntülerine, örneğin DsPCBSD+ @lv2024dspcbsd gibi bir veri
setine taşınıp taşınamayacağı sınanmamıştır. Ayrıca resmi ayrım görüntü düzeyinde olduğundan aynı
seriden gelen benzer görüntüler hem eğitimde hem testte bulunabilir (@sec-kumeler); bu, sonuçları bir
ölçüde iyimser gösterebilir. Üçüncüsü hız değerleri bir ön ölçümdür (@sec-hiz-protokol);
demo bilgisayarındaki kesin ölçümde mutlak değerler, belki sıralama da değişebilir. Dördüncüsü bütün
modeller tek ve aynı eğitim ayarıyla eğitilmiştir. Bu, eşit koşul ilkesinin gerektirdiği bilinçli bir
seçimdir; ancak bazı modeller kendilerine özel ayarlarla daha yüksek doğruluğa ulaşabilir, dolayısıyla
bulunan farklar "aynı ayarlardaki" farklardır. Son olarak test kümesinde olası etiket hataları vardır
(@sec-tartisma). Bunları bağımsız bir kaynakla doğrulamadığımız için test kümesini değiştirmedik; kalan
yaklaşık %1’lik hatanın bir bölümü bu örneklerden gelebilir.

Final rapora kadar planlanan adımlar şunlardır:

- *Kesin hız ölçümü:* demo bilgisayarında, güç adaptörü takılıyken ve diğer uygulamalar kapalıyken üç
  koşunun medyanı. Tablo ve şekiller ölçüm dosyasından yeniden üretilecektir.
- *INT8 nicemleme:* seed 42 modelleriyle doğrulama kümesinde yapılan ön denemede ShuffleNetV2 doğruluk
  kaybı olmadan nicemlenmiştir. EfficientFormer-L1’de en iyi sonuç, Percentile kalibrasyonuyla ve
  yalnızca Conv, MatMul ve Gemm katmanları nicemlendiğinde elde edilmiştir (−0,57 puan). MobileNetV2
  denenen her ayarda yaklaşık 5 puan kaybetmektedir ve bu sorun henüz çözülmemiştir. Bunlar ön
  bulgulardır; test kümesinde ölçüm yapılmamıştır.
- *Bozulmalara karşı sağlamlık testi:* modellerin gürültü ve bulanıklık gibi görüntü bozulmalarında
  ne kadar doğruluk kaybettiğinin ölçülmesi.
- *Final rapor ve sunum:* yukarıdaki sonuçların eklenmesi ve demonun sunum bilgisayarında denenmesi.
