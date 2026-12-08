#import "../ortak.typ": *

= Veri ve Yöntem <sec-yontem>

Bu bölümde veri setinin sınıflandırma görevine nasıl dönüştürüldüğü, kümelerin nasıl ayrıldığı, altı
modelin ortak eğitim koşulları, değerlendirme ve istatistik yöntemleri, hız ölçüm protokolü ve
Grad-CAM uygulaması anlatılmaktadır.

== DeepPCB veri seti

DeepPCB @tang2019deeppcb @deeppcb_repo, her biri kusurlu bir test görüntüsü ile ona hizalanmış hatasız
bir şablon (template) görüntüden oluşan 1.500 görüntü çifti içerir. Görüntüler yaklaşık 48 piksel/mm
çözünürlüklü doğrusal bir CCD taramasından 640×640 piksel boyutunda kesilmiş, şablon eşleme ile
hizalanmış ve eşikleme ile ikili (siyah-beyaz) hâle getirilmiştir. Test görüntülerindeki her kusur,
eksenlere hizalı bir sınırlayıcı kutu (bounding box) ve tür numarasıyla etiketlenmiştir; her etiket
satırı `x1 y1 x2 y2 tür` biçimindedir. Altı kusur türü vardır: open (açık devre), short (kısa devre),
mousebite (fare ısırığı), spur (çıkıntı), copper (fazladan bakır, _spurious copper_) ve pinhole (iğne
deliği). Deponun açıklamasına göre gerçek görüntülerde kusur az olduğu için her test görüntüsüne kusur
desenlerine uygun yapay kusurlar elle eklenmiş ve görüntü başına 3–12 kusur elde edilmiştir
@deeppcb_repo. Resmi ayrımda `trainval.txt` 1.000, `test.txt` 500 görüntü içerir. Veri seti yalnızca
araştırma amaçlı kullanılabilmektedir; bu çalışmadaki kullanım da bu kapsamdadır.

== Kusur kesimlerinin çıkarılması

DeepPCB bir nesne tespiti (object detection) veri setidir; bu çalışmadaki görev ise sınıflandırmadır.
Bu nedenle her kusur, etiketteki kutuya göre test görüntüsünden kesilerek tek etiketli bir örneğe
dönüştürülmüştür. Kesim penceresi, kusurun merkezine oturan bir karedir; kenar uzunluğu
max(64, 1,6 × kutunun uzun kenarı) pikseldir. Böylece kesim, kusurun çevresindeki iz ve pedlerden bir
miktar bağlam da içerir; 64 piksellik alt sınır çok küçük kusurlarda bu bağlamın kaybolmasını önler.
Pencere görüntü sınırını aşarsa görüntünün içine kaydırılır; bu az sayıdaki durumda kusur kesimde
kalır ama tam ortada olmaz. Kesimler bikübik aradeğerlemeyle 224×224 piksele büyütülür
(@fig-ornekler). Hatasız şablon görüntüler sınıflandırmada kullanılmaz.

Kutular DeepPCB etiketlerinden gelir: model kusurun yerini bulmaz, yalnızca kendisine verilen kesimin
türünü tahmin eder. Bu fark, sonuçların tespit çalışmalarının mAP değerleriyle neden birebir
karşılaştırılamayacağını açıklar (Bölüm 2). Kesim işlemi `prepare_deeppcb.py` betiğiyle yapılır;
betik varsayılan ayarlarla çalıştırıldığında toplam
#binlik(S.kume.train.toplam + S.kume.val.toplam + S.kume.test.toplam) kesim üretir ve küme sayıları
(@tab-kume) birebir yeniden elde edilir.

#figure(image("/rapor/final/sekiller/ornek_kesimler.png", width: 60%), placement: auto, caption: [Her sınıftan dört test kesimi (224×224).]) <fig-ornekler>

== Kümeler ve veri sızıntısının önlenmesi <sec-kumeler>

Orijinal eğitim-test ayrımı korunmuştur: `test.txt` içindeki 500 görüntü test kümesini oluşturur ve
yalnızca son ölçümde kullanılır. `trainval.txt` içindeki 1.000 görüntü, görüntü düzeyinde rastgele
(seed~0) %85 eğitim ve %15 doğrulama (validation) kümesi olarak ayrılmıştır. Bu raporda _kart_
sözcüğü, DeepPCB’deki tek bir 640×640 piksellik test görüntüsünü ifade eder (ör. 44000020 kartı).
Ayrım tek tek kesimler üzerinden değil görüntüler üzerinden yapıldığı için aynı görüntüden kesilen
bütün kusurlar aynı kümeye düşer; betik, kümeler arasında ortak görüntü bulunmadığını ayrıca denetler.
Bu güvence görüntü düzeyindedir, çünkü resmi ayrım da görüntü düzeyindedir: görüntülerin toplandığı
11 grup klasörünün 7’si hem `trainval.txt` hem `test.txt` içinde yer alır ve bu gruplar büyük
olasılıkla aynı kart ya da tarama serisinden gelir; yalnızca 4 grup (500 test görüntüsünün 332’si)
yalnızca testtedir. Dolayısıyla aynı görüntünün kesimleri kümeler arasında karışmaz, ancak aynı
seriden gelen benzer görüntüler hem eğitimde hem testte bulunabilir.

Bu önlem gereklidir, çünkü aynı görüntüden gelen kesimler aynı iz desenini ve aynı tarama koşullarını
paylaşır, yakın kusurlarda ise kesimler üst üste de binebilir. Kesim düzeyinde rastgele bir ayrım
yapılsaydı model, testte eğitimde gördüğü görüntülerin parçalarıyla karşılaşacak ve skorlar olduğundan
yüksek çıkacaktı. Bu tür veri sızıntısının (data leakage) sonuçları şişirdiği, görüntüyü yamalara
bölen tıbbi görüntü çalışmalarında ve genel olarak makine öğrenmesine dayalı araştırmalarda
belgelenmiştir @bussola2021leakage @kapoor2023leakage. Kümelerdeki görüntü ve kusur sayıları
aşağıda verilmiştir (@tab-kume). Sınıflar görece dengelidir: her kümede en kalabalık sınıf, en az
örneği olan sınıfın en çok yaklaşık 1,5 katıdır.

#figure(kume-tablosu(), caption: [Kümelerdeki görüntü ve kusur sayıları.]) <tab-kume>

== Eğitim koşulları

Altı mimarinin tümü ImageNet-1k üzerinde ön eğitilmiş (pretrained) ağırlıklarla başlatılmıştır
(@tab-modeller). Beş model `timm` kütüphanesinden, ShuffleNetV2 ise `torchvision` kütüphanesinden
alınmıştır @timm_repo; ShuffleNetV1’in hazır ön eğitimli ağırlığı bulunmadığından ShuffleNet ailesi
V2 ile temsil edilmiştir. Tablodaki `timm` ağırlık etiketleri `timm`~1.0.31 sürümünün
varsayılanlarıdır. Bu sürüm hem Kaggle'daki deneme koşusunda hem de geliştirme bilgisayarında
kayıtlıdır ve etiketler bu sürümle denetlenmiştir.
Her modelin sınıflandırma katmanı 6 çıkışlı yeni bir katmanla değiştirilmiş ve ağın tamamı ince
ayarlanmıştır (fine-tuning); hiçbir katman dondurulmamıştır.

#figure(
  table(
    .._ayar, columns: 3, align: (left, left, left),
    table.hline(),
    _baslik([Model], [Kütüphane], [Ön eğitimli ağırlık]),
    table.hline(stroke: 0.5pt),
    [MobileNetV1 @howard2017mobilenets], [`timm`], [`mobilenetv1_100.ra4_e3600_r224_in1k`],
    [MobileNetV2 @sandler2018mobilenetv2], [`timm`], [`mobilenetv2_100.ra_in1k`],
    [MobileNetV3-Large @howard2019mobilenetv3], [`timm`], [`mobilenetv3_large_100.ra_in1k`],
    [MobileNetV4-Conv-S @qin2024mobilenetv4], [`timm`], [`mobilenetv4_conv_small.e2400_r224_in1k`],
    [ShuffleNetV2 @ma2018shufflenetv2], [`torchvision`], [`shufflenet_v2_x1_0` (IMAGENET1K_V1)],
    [EfficientFormer-L1 @li2022efficientformer], [`timm`], [`efficientformer_l1.snap_dist_in1k`],
    table.hline(),
  ),
  caption: [Karşılaştırılan mimariler ve başlangıç ağırlıkları (hepsi ImageNet-1k).],
) <tab-modeller>

Bütün modeller aynı betikle (`train.py`) ve aynı ayarlarla eğitilmiştir (@tab-egitim). Kayıp,
etiket yumuşatmalı (label smoothing) çapraz entropidir @muller2019labelsmoothing; eğitim Kaggle'da
NVIDIA T4 GPU üzerinde karma duyarlıkla (mixed precision) yapılmıştır.

#figure(
  table(
    .._ayar, columns: 2, align: (left, left),
    table.hline(),
    _baslik([Ayar], [Değer (altı modelde aynı)]),
    table.hline(stroke: 0.5pt),
    [Epoch / batch boyutu], [#S.kosullar.epochs / #S.kosullar.batch],
    [Eniyileyici], [AdamW, weight decay 0,05],
    [Öğrenme oranı], [OneCycle çizelgesi, en yüksek 10#super[−3], ısınma payı %15],
    [Kayıp], [Çapraz entropi, etiket yumuşatma 0,1],
    [Girdi], [224×224, ImageNet ortalaması ve standart sapmasıyla normalleştirme],
    [Artırma (yalnızca eğitim)], [Yatay ve dikey çevirme; 0°, 90°, 180°, 270° döndürme; \ `RandomResizedCrop` (alan 0,8–1,0; en-boy oranı 0,9–1,1)],
    [Model seçimi], [En yüksek doğrulama doğruluğunu veren epoch'un ağırlıkları],
    [Donanım], [Kaggle, NVIDIA T4 GPU, karma duyarlık],
    [Tekrar], [Seed 42, 43 ve 44 (küme ayrımı üçünde de aynı)],
    table.hline(),
  ),
  caption: [Eğitim ayarları (`train.py`; her koşuda `kosullar.json` dosyasına kaydedilir).],
) <tab-egitim>

Görüntüler ikili olduğu için renk artırma kullanılmamıştır. `RandomResizedCrop`, ölçekteki küçük
değişimlerle modelin farklı büyüklükteki kusurlara dayanıklı olması için tutulmuştur. Kusur kesimin
ortasında bulunduğundan bu kırpma onu kadrajdan çıkarmaz; yalnızca görüntü kenarına yakın, penceresi
kaydırılmış kesimlerde kusurun bir kenarı kırpılabilir. Doğrulama ve test görüntülerine artırma
uygulanmaz.

Hiçbir modele özel ayar yapılmamıştır; eşit koşul ilkesi bunu gerektirir ve kullanılan ayarlar her
koşuda bir dosyaya (`kosullar.json`) kaydedilmiştir. Her epoch sonunda doğrulama doğruluğu ölçülmüş ve
en yüksek doğrulama doğruluğunu veren ağırlıklar saklanmıştır. Test kümesi bu ağırlıklarla her model
ve seed için yalnızca bir kez ölçülmüş, test sonuçlarına bakılarak hiçbir ayar değiştirilmemiştir.
Bütün süreç 42, 43 ve 44 seed değerleriyle üç kez tekrarlanmıştır; seed sınıflandırma katmanının
başlangıç değerlerini, veri sırasını ve artırmaları etkiler, küme ayrımı ise üç tekrarda da aynıdır.

== Değerlendirme ve istatistiksel karşılaştırma

Her model için test kümesinde Accuracy, Precision, Recall ve Macro-F1 hesaplanmış, karışıklık matrisi
(confusion matrix) çıkarılmıştır. Precision, Recall ve F1 makro ortalamadır: altı sınıfın değerleri
sınıf büyüklüğüyle ağırlıklandırılmadan ortalanır, böylece her sınıf sonuca eşit katkı yapar. Metrikler,
ONNX biçimindeki (fp32) modellerin test kümesindeki tahminlerinden CPU üzerinde hesaplanmıştır; bu
değerlerin eğitim sırasında GPU'da elde edilen değerlerden farkı en çok 0,1 puandır. Her metrik üç
seed'in ortalaması ± örneklem standart sapması olarak verilir. Tek bir seed ile yapılan
karşılaştırmalar, seed'den kaynaklanan değişkenlik modeller arasındaki farklar kadar büyük
olabildiği için yanıltıcı olabilir @bouthillier2021.

Model çiftleri arasındaki doğruluk farkının anlamlı olup olmadığı, aynı
#binlik(S.kume.test.toplam) test kesimi üzerinde kesin (binom) McNemar testiyle sınanmıştır
@mcnemar1947 @dietterich1998. Test yalnızca iki modelin ayrıştığı örneklere bakar: $b$, A modelinin
doğru, B modelinin yanlış bildiği; $c$ ise tersi olan kesimlerin sayısıdır. Sıfır hipotezi altında
$X tilde.op "Binom"(b + c, 1\/2)$ olmak üzere iki yönlü p değeri
$p = min(1, 2 dot P(X <= min(b, c)))$ olarak hesaplanır. Her seed'de altı modelin 15 çifti
karşılaştırıldığı için p değerleri Holm yöntemiyle düzeltilmiş @holm1979 ve anlamlılık düzeyi
α = 0,05 alınmıştır. Ayrıca bir duyarlılık analizi olarak bütün metrikler ve testler, test
görüntüsü 44000020’den çıkan kesimler dışarıda bırakılarak yeniden hesaplanmıştır; bunun gerekçesi
Bölüm 5’te tartışılmaktadır.

== Hız ölçüm protokolü <sec-hiz-protokol>

Eğitilen her model ONNX biçimine (opset 18) aktarılmış ve ağırlıklar tek bir dosyada toplanmıştır.
Aktarımdan sonra ONNX çıktısı PyTorch çıktısıyla karşılaştırılarak doğrulanmıştır. Çıkarım süresi
GPU'da değil, ONNX Runtime #S.onnxruntime ile CPU üzerinde ölçülür: #S.threads iş parçacığı (thread),
tek görüntü (batch 1), 1×3×224×224 boyutunda fp32 girdi. Isınma (warm-up) çalıştırmalarından sonra #S.runs ölçümün medyanı çıkarım süresi olarak alınır; FPS bu medyandan
(1000 / ms) hesaplanır. Parametre sayısı ve model boyutu, 6 sınıflı yeni sınıflandırma katmanıyla
ölçülür; bu yüzden değerler modellerin ImageNet sürümleri için yayımlanan değerlerden küçüktür. Model
boyutu, ONNX dosyasının (fp32) diskteki boyutudur.

Raporda yer alan süre ve FPS değerleri bir _ön ölçümdür_; tablolarda yıldız işaretiyle (#onolcum),
altyazılarda "#hiz-notu" notuyla gösterilir. Bu değerler bir dizüstü bilgisayarda (#cihaz), pil ile
çalışırken ve başka uygulamalar açıkken alınmıştır. Bu koşullarda iki
koşu arasında %4–12 fark gözlenmiştir; modellerin hız sıralaması ise değişmemiştir. Kesin
ölçüm, canlı demonun yapılacağı bilgisayarda, güç adaptörü takılıyken ve diğer uygulamalar kapalıyken,
üç koşunun medyanı alınarak yapılacaktır. Tablolar ölçüm dosyasından otomatik üretildiği için kesin
ölçümden sonra güncellenecektir.

== Grad-CAM

Modellerin kararı verirken kesimin hangi bölgesine dayandığını görmek için Grad-CAM
@selvaraju2017gradcam kullanılmıştır. Tahmin edilen sınıfın skorunun son özellik haritasına göre
gradyanı alınır; her kanalın ağırlığı bu gradyanın uzamsal ortalamasıdır. Kanalların ağırlıklı
toplamına ReLU uygulanır, sonuç 224×224’e büyütülür ve [0, 1] aralığına ölçeklenir. Son özellik
haritası, `timm` modellerinde sınıflandırma başından önceki `forward_features` çıktısı, ShuffleNetV2’de
ise `conv5` katmanının çıktısıdır. EfficientFormer-L1’in son aşaması bir (B, N, C) belirteç (token)
dizisi verdiğinden bu dizi √N × √N boyutunda kare bir haritaya çevrilir. Grad-CAM görselleri seed 42
modelleriyle üretilmiştir.
