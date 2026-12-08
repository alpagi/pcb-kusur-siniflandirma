#import "../ortak.typ": *

= Giriş <sec-giris>

Baskılı devre kartı (PCB) üretiminde açık devre, kısa devre ya da fazladan bakır gibi kusurların
kartlar sonraki aşamalara geçmeden bulunması gerekir. Bu muayene büyük ölçüde otomatik optik muayene
(automated optical inspection, AOI) sistemleriyle yapılır ve görüntü işleme, makine öğrenmesi ve derin
öğrenmeye dayalı pek çok yöntem önerilmiştir @ling2023survey. Muayene üretim hattında ve çoğu zaman
sınırlı donanımda gerçek zamanlı çalışmak zorunda olduğu için doğruluk kadar çıkarım süresi,
parametre sayısı ve model boyutu da önemlidir. Mobil cihazlar için tasarlanmış hafif mimariler bu
kısıtlar için doğal adaylardır; ancak bu mimarilerin kendi makalelerindeki karşılaştırmalar ImageNet
üzerindedir ve PCB literatüründe aynı modelin skoru bile çalışmadan çalışmaya değişmektedir
(@sec-literatur).

DeepPCB @tang2019deeppcb bir tespit veri setidir: her kusur bir kutu ve tür numarasıyla etiketlenmiştir.
Bu çalışmada görev sınıflandırmadır; her kusur etiket kutusuna göre görüntüden kesilir ve modelden
yalnızca türünü bulması istenir. Bu seçimin nedeni, mimarileri aynı görevde ve aynı girdiyle
karşılaştırmaktır. Bir tespit modelinin başarımı omurganın yanında tespit başlığına, çapa (anchor)
ayarlarına ve son işlemeye de bağlıdır; bu öğeler mimari farkını karıştırır. Kesim sınıflandırmasında
ise modeller arasında değişen tek şey ağın kendisidir. Bunun bedeli, kusurun yerini bulma
(yerelleştirme) adımının ölçülmemesidir (@sec-tartisma).

Çalışmanın katkıları, ders kapsamında istenen altı maddeyle eşleşecek biçimde şunlardır:

- Altı hafif mimarinin (MobileNetV1–V4, ShuffleNetV2, EfficientFormer-L1) aynı betik, aynı ayarlar
  ve aynı veriyle eğitilip test edilmesi (@sec-yontem).
- Accuracy, Precision, Recall, Macro-F1 ve karışıklık matrislerinin üç seed ortalaması ± standart
  sapma olarak verilmesi ve model farklarının kesin McNemar testiyle sınanması (@sec-sonuclar).
- Parametre sayısı, model boyutu, CPU çıkarım süresi ve FPS ölçümü (@tab-verim; şimdilik ön ölçüm).
- Doğru ve hatalı sınıflanan örnekler için Grad-CAM görselleştirmeleri (@fig-gradcam, @fig-gradcam-hata).
- Orijinal eğitim-test ayrımının görüntü düzeyinde korunması: aynı karttan kesilen kusurlar eğitim ve
  test kümelerine karışmaz (@tab-kume).
- DeepPCB literatürünün incelenmesi ve sonuçların, görev farkı belirtilerek literatürle
  karşılaştırılması (@sec-literatur, @tab-lit-karsilastirma).

Bunlara ek olarak bir test görüntüsündeki veri kalitesi sorunu raporlanmış ve duyarlılık analiziyle
incelenmiş (@tab-haric), modellerin canlı olarak gösterildiği bir demo hazırlanmıştır (@sec-demo).

Raporun geri kalanı şöyle düzenlenmiştir: @sec-literatur DeepPCB literatürünü ve mimarileri,
@sec-yontem veri hazırlamayı ve deney düzenini, @sec-sonuclar sonuçları, @sec-tartisma tartışmayı
ve literatür karşılaştırmasını, @sec-demo canlı demoyu, @sec-sinirliliklar sınırlılıkları ve sonraki
adımları, @sec-sonuc sonucu ve @sec-sorular görüşünüzü almak istediğimiz konuları içerir. Hata
galerisi, model bazında karışıklık matrisleri ve çalıştırma komutları eklerde verilmiştir
(@ek-galeri, @ek-karisiklik, @ek-komutlar).
