#import "../ortak.typ": *

#heading(numbering: none, outlined: false)[Özet]

Bu çalışmada altı hafif mimari, MobileNetV1, MobileNetV2, MobileNetV3-Large, MobileNetV4-Conv-S,
ShuffleNetV2 ve EfficientFormer-L1, baskılı devre kartı (PCB) kusurlarının türünü sınıflandırma
görevinde aynı eğitim ve test koşullarında karşılaştırılmıştır. Tespit veri seti olan DeepPCB’deki her
kusur, etiket kutusuna göre kesilerek altı sınıflı (open, short, mousebite, spur, copper, pinhole) bir
sınıflandırma görevine dönüştürülmüştür. Orijinal eğitim-test ayrımı görüntü düzeyinde korunmuş,
ImageNet ön eğitimli modeller aynı ayarlarla ince ayarlanmış ve eğitim üç farklı seed ile
tekrarlanmıştır. Resmi test kümesinin #binlik(S.kume.test.toplam) kesiminde altı modelin ortalama
doğruluğu yaklaşık %98,5–99,1 aralığındadır. Kesin McNemar testi ve Holm düzeltmesiyle yapılan
karşılaştırmada model farkları tutarlı biçimde anlamlı çıkmamıştır; bu nedenle modeller arasındaki
seçimi hız ve boyut belirlemektedir. CPU üzerinde ONNX Runtime ile yapılan hız ölçümüne göre (#hiz-notu)
#(S.ozet.en_hizli) en hızlı modeldir ve en yüksek ortalama doğruluğu veren #(S.ozet.en_dogru) ile
istatistiksel olarak ayırt edilemeyen bir doğruluğa yaklaşık #S.ozet.param_kat kat daha az
parametreyle ve yaklaşık #S.ozet.hiz_kat kat daha kısa sürede ulaşmaktadır. Ayrıca bir test
görüntüsünün üzerine kutu ve sınıf adları çizilmiş olduğu bulunmuş ve bu görüntü hariç tutularak bir
duyarlılık analizi yapılmıştır. Kutular etiketlerden hazır alındığı için sonuçlar, literatürdeki tespit
çalışmalarının mAP değerleriyle birebir karşılaştırılamaz.

#v(0.4em)
*Anahtar kelimeler:* PCB kusur sınıflandırması, DeepPCB, hafif sinir ağları, MobileNet, ShuffleNetV2,
EfficientFormer, ONNX Runtime
