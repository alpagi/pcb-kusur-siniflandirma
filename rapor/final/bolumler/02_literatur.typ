#import "../ortak.typ": *

// Literatur tablolarindaki sayilar reports/DeepPCB literatür karşılaştırması.md (Tablo 1, 2, 4)
// ile birebir aynidir; isaretler: † yalnizca ozet/arama parcasi, ‡ hakemsiz, § kendi icinde tutarsiz.
#let _kucuk(govde) = { set text(size: 8.5pt); set par(justify: false); govde }
#let _not(icerik) = align(left, text(size: 8pt, icerik))

= Literatür <sec-literatur>

Bu bölümde DeepPCB üzerindeki tespit çalışmaları, kesilmiş PCB kusurlarını sınıflandıran az sayıdaki
çalışma ve karşılaştırdığımız altı hafif mimari özetlenmektedir. Literatür taraması genel web
aramalarıyla ve yayınların erişilebilen tam metinleriyle sınırlıdır; IEEE Xplore ve Scopus doğrudan
taranmamıştır. Tablolardaki işaretler şunlardır: † sayı yalnızca özetten ya da arama sonucu
parçasından alınmıştır; ‡ kaynak hakemli değildir (ön baskı, GitHub); § kaynakta kendi içinde
tutarsız sayılar vardır.

== DeepPCB ve tespit çalışmaları

DeepPCB, Tang ve arkadaşlarının hakemsiz bir arXiv ön baskısıyla tanıtılmıştır @tang2019deeppcb.
Önerilen yöntem, test görüntüsü ile hizalanmış şablon görüntünün farkını kullanan ve grup piramit
havuzlama (group pyramid pooling, GPP) içeren bir dedektördür. Bu yöntem %98,6 mAP, %98,2 F-score ve
62 FPS bildirmektedir; hızın hangi donanımda ölçüldüğü yazılmamıştır. Resmi değerlendirmede bir
tespitin doğru sayılması için IoU değerinin 0,33’ten büyük olması yeterlidir; sonraki çalışmaların
çoğu ise 0,5 eşiğini kullanır.

Sonraki çalışmaların neredeyse tamamı DeepPCB’yi tespit görevi için kullanmış ve sonuçları mAP
olarak vermiştir (@tab-lit-tespit). Güncel YOLO türevleri mAP\@0.5 ölçütünde %96–99,3 aralığında
toplanmaktadır. Bu aralıkta farklar küçüktür: örneğin YOLO-SAM’ın YOLOv8n’e göre kazancı 0,17 puandır,
beş koşunun standart sapması ise 0,28–0,32 puandır @zhong2026yolosam. Kiobya ve arkadaşları
çalışmaların çoğunun yalnızca IoU = 0,5’teki mAP’e baktığını eleştirmiş ve daha katı olan
mAP\@0.5:0.95 ölçütünü öne çıkarmıştır @kiobya2024. İncelediğimiz yayınlarda ayrım protokolleri de
dağınıktır. Orijinal çalışma dışında resmi 1.000/500 ayrımını açıkça kullanan tek çalışma Kiobya ve
arkadaşlarınınkidir; diğerleri rastgele 8:1:1 ya da 80/10/10 ayrımları kullanmış ya da ayrımı
belirtmemiştir. Aynı temel modelin skoru da makaleden makaleye değişmektedir: YOLOv8’in DeepPCB’deki
mAP\@0.5 değeri dört farklı çalışmada 92,6, 94,7, 97,1 ve 99,05 olarak verilmiştir
@song2025yolohdew @chen2025msyolo @edula2026refdiffnet @zhong2026yolosam. Uygulama ve eğitim
ayrıntılarının etkisi mimari farklarından büyük görünmektedir. Bu gözlem, bu çalışmada altı modeli
tek ve aynı eğitim düzeniyle eğitme kararımızın temel gerekçelerinden biridir.

#figure(
  _kucuk(table(
    .._ayar, columns: (1.35fr, 1.3fr, 1.15fr, 0.95fr, 0.85fr, 1.05fr),
    align: (left, left, left, center, center, left),
    table.hline(),
    _baslik([Çalışma], [Model], [Ayrım], [mAP\@0.5 (%)], [mAP\@0.5:0.95 (%)], [Hız / donanım]),
    table.hline(stroke: 0.5pt),
    [Tang ve ark., 2019 ‡ @tang2019deeppcb], [GPP, şablon farkı], [resmi 1.000/500], [98,6 (IoU > 0,33)], [–], [62 FPS (donanım belirtilmemiş)],
    [Du ve ark., 2023 § @du2023yolombbi], [YOLO-MBBi (YOLOv5s)], [belirsiz; 3 rastgele ayrımın ortalaması], [99,0], [–], [69,5 FPS (RTX 3060)],
    [Kiobya ve ark., 2024 @kiobya2024], [Cascade R-CNN R50 + ACASEM], [resmi 1.000/500], [tek değer verilmemiş], [78,4 (640) / 79,5 (800)], [FPS yok (V100 / RTX 3080)],
    [Liu ve ark., 2024 @liu2024yolobfrv], [YOLO-BFRV (YOLOv8)], [belirtilmemiş], [98,6 (mAP türü belirtilmemiş)], [–], [2,9 M parametre],
    [Song ve ark., 2025 @song2025yolohdew], [YOLO-HDEW (YOLOv8)], [belirtilmemiş], [98,9], [80,1], [DeepPCB için yok],
    [Elsharkawy, 2025 § @elsharkawy2025yolov11], [YOLOv11-PCB], [rastgele 80/10/10, "3.600 görüntü"], [98,9], [81,0], [227,2 FPS (2× RTX 3070)],
    [Zhong ve ark., 2026 @zhong2026yolosam], [YOLO-SAM (YOLOv8n)], [rastgele ≈ 8:1:1], [99,22 ± 0,28 (5 koşu)], [80,12 ± 0,58], [DeepPCB için yok],
    [Edula ve ark., 2026 ‡ @edula2026refdiffnet], [YOLOv9e + RefDiffNet], ["yayımlandığı gibi" (resmi ayrım adıyla anılmıyor)], [99,3], [86,1], [verilmemiş],
    table.hline(),
  )) + _not[‡ hakemsiz ön baskı. § Du ve ark.: ayrımı anlatan cümle bozuk, resmi ayrım değil. Elsharkawy: aynı değer bir tabloda 97,7, diğerinde 98,9; "3.600 görüntü" 1.500 çiftle uyuşmuyor.],
  placement: auto,
  caption: [DeepPCB üzerinde tespit sonuçları (önerilen modeller, yayımlandıkları biçimde).],
) <tab-lit-tespit>

== Kesilmiş kusurların sınıflandırılması

Tespit literatürünün aksine, kesilmiş PCB kusurlarını sınıflandıran çalışmalar azdır ve örnek birimi,
veri seti ve ayrım bakımından birbirinden çok farklıdır (@tab-lit-sinif). Bulduğumuz kadarıyla resmi
görüntü düzeyi ayrımla DeepPCB kesimlerini sınıflandıran hakemli bir yayın yoktur. DeepPCB üzerinde
sınıflandırma sonucu veren tek hakemli yayın PCBVisionNet’tir @albalooshi2026pcbvisionnet; ancak
kusurları kesmeden bütün görüntüleri ya da karoları kullanır ve birden çok kusur türü içeren bir
görüntüye tek etiketin nasıl verildiğini açıklamaz. Protokolü bize en yakın çalışma, DeepPCB kusurlarını
kutunun çevresine %15 pay bırakarak kesen ve ayrımı kesmeden önce kart düzeyinde yapan hakemsiz bir
GitHub projesidir @sudeepsamarth_github. PKU-Market-PCB üzerinde daha yüksek sonuçlar bildirilmiştir;
ancak bu veri seti renklidir, sınıfları farklıdır ("missing hole") ve TRIBRID ön baskısında kesimler
kesim düzeyinde rastgele bölünmüştür @asuti2026tribrid. Bu ayrımda aynı karttan kesimler hem eğitime
hem teste düşebilir; incelediğimiz yayınlarda bu sızıntıyı açıkça tartışan hakemli bir PCB çalışması
bulamadık.

#figure(
  _kucuk(table(
    .._ayar, columns: (1.25fr, 0.85fr, 1.15fr, 1.1fr, 1.15fr, 1fr),
    align: (left, left, left, left, left, left),
    table.hline(),
    _baslik([Çalışma], [Veri seti], [Örnek birimi], [Ayrım], [Sonuç (%)], [Bizimle karşılaştırma]),
    table.hline(stroke: 0.5pt),
    [PCBVisionNet § @albalooshi2026pcbvisionnet], [DeepPCB], [bütün görüntü ya da karo (512×512)], [1.050/225/225 (resmi değil)], [Acc 98,27], [orta–düşük (farklı birim)],
    [Sudeep-Samarth ‡ @sudeepsamarth_github], [DeepPCB], [kusur kesimi (kutu + %15 pay, 224×224)], [kart düzeyinde 80/20], [MobileNetV2 Acc 98,83], [yüksek, ama hakemsiz],
    [Huang ve Wei § @huang2019pku], [PKU-Market-PCB], [kutu kesimi (64×64)], [açıklanmamış], [ort. 97,74 (recall anlamında)], [düşük (farklı veri)],
    [TRIBRID ‡ @asuti2026tribrid], [PKU-Market-PCB], [kutu kesimi (224×224)], [kesim düzeyinde rastgele 70:15:15], [Acc 99,32–100], [düşük (sızıntı riski)],
    table.hline(),
  )) + _not[‡ hakemsiz. § PCBVisionNet: bir şekil altyazısında doğruluk 98,67, tablo ve metinde 98,27. Huang ve Wei: "precision" adıyla verilen değer tanımına göre recall’dur; sınıf bazında test sayılarının toplamı (1.132) verilen toplamla (1.148) tutmaz.],
  caption: [PCB kusur sınıflandırması bildiren çalışmalar.],
) <tab-lit-sinif>

== Hafif mimariler

Karşılaştırdığımız altı mimarinin hepsi mobil ve gömülü cihazlar için tasarlanmıştır. MobileNetV1,
standart evrişimi derinlemesine ayrılabilir evrişimle (depthwise separable convolution), yani kanal
başına uzamsal bir evrişim ve ardından 1×1 evrişimle değiştirerek hesap yükünü azaltır
@howard2017mobilenets. MobileNetV2, dar katmanlar arasında kısayol bağlantısı kuran ters artık
(inverted residual) blokları ve bilgi kaybını önlemek için doğrusal darboğaz (linear bottleneck)
katmanlarını ekler @sandler2018mobilenetv2. MobileNetV3, mimarisini donanım farkındalıklı sinir ağı
mimarisi aramasıyla (NAS) bulur; sıkma-uyarma (squeeze-and-excitation, SE) blokları ve h-swish
aktivasyonu kullanır @howard2019mobilenetv3. MobileNetV4, önceki blokları tek bir esnek yapıda
birleştiren evrensel ters darboğaz (universal inverted bottleneck, UIB) bloğunu önerir ve mobil CPU,
DSP, GPU ve hızlandırıcıların çoğunda aynı anda verimli olmayı hedefler @qin2024mobilenetv4.
ShuffleNetV2, FLOPs’un hızın yalnızca dolaylı bir ölçütü olduğunu savunur; bellek erişim maliyetini
azaltan dört tasarım kuralı ortaya koyar ve kanal bölme ile kanal karıştırma (channel shuffle)
işlemlerini kullanır @ma2018shufflenetv2. EfficientFormer-L1 ise gecikmeyi doğrudan hedef alan bir
görü dönüştürücüsüdür (vision transformer); ilk aşamalarda evrişim ve havuzlama tabanlı bloklar
kullanır, öz dikkati (self-attention) yalnızca son aşamada uygular ve tasarımını iPhone 12’de ölçülen gecikmeye göre yapar
@li2022efficientformer.

Kullandığımız ağırlıkların ImageNet değerleri @tab-mimari içinde verilmiştir. `timm` ağırlıkları
kütüphanenin kendi eğitim tarifleriyle eğitildiği için orijinal makalelerdeki değerlerden genellikle
yüksektir; örneğin MobileNetV1 için fark yaklaşık 5 puandır.

#figure(
  _kucuk(table(
    .._ayar, columns: (1.55fr, 1.45fr, 1.1fr, 0.85fr, 0.95fr, 1fr), align: (left, left, center, center, center, center),
    table.hline(),
    _baslik([Model], [Ağırlık etiketi], [ImageNet top-1, bu ağırlık (%)], [Parametre (M)], [MACs (G)], [Orijinal makale top-1 (%)]),
    table.hline(stroke: 0.5pt),
    [MobileNetV1], [`ra4_e3600_r224_in1k`], [75,39], [4,23], [0,6], [70,6],
    [MobileNetV2], [`ra_in1k`], [72,91], [3,50], [0,3], [72,0],
    [MobileNetV3-Large], [`ra_in1k`], [75,78], [5,48], [0,2], [75,2],
    [MobileNetV4-Conv-S], [`e2400_r224_in1k`], [73,76], [3,77], [0,2], [73,8],
    [ShuffleNetV2 1×], [`IMAGENET1K_V1`], [69,36], [2,28], [0,146 (FLOPs)], [69,4],
    [EfficientFormer-L1], [`snap_dist_in1k`], [80,50], [12,29], [1,3], [79,2 / 80,2#super[a]],
    table.hline(),
  )) + _not[Ağırlık etiketlerinin tam adları için bkz. @tab-modeller. Parametre sayıları 1.000 sınıflı ImageNet başlığıyla verilmiştir; 6 sınıflı modellerimizde daha azdır (@tab-verim). #super[a] 300 epoch / 1.000 epoch, damıtılmış. Kaynak: `timm` sonuç dosyası, model kartları ve `torchvision` kaynak kodu @timm_repo; orijinal makale değerleri her mimarinin kendi makalesinden.],
  caption: [Kullanılan ön eğitimli ağırlıkların ImageNet-1k değerleri (224×224).],
) <tab-mimari>

PCB literatüründe bu mimariler çoğunlukla bir YOLO ya da DETR dedektörünün omurgası olarak
görünmektedir; örneğin YOLOv7 tabanlı bir modelde ShuffleNetV2, MobileNetV3-Small ve PP-LCNet omurgaları
karşılaştırılmış @wang2025ldlf, YOLOv4’te MobileNetV3 ve MobileNetV2 omurgaları denenmiştir
@liao2021yolov4mn3. İncelediğimiz PCB yayınlarında EfficientFormer’ı kullanan bir çalışmaya
rastlamadık; MobileNetV4 ise yalnızca dedektör omurgası ya da temel model olarak geçmektedir
@hu2026microdetr. Bu çalışmalar hızı neredeyse her zaman masaüstü GPU’sunda FPS olarak verir; ONNX
Runtime ile CPU gecikmesi bildiren bir PCB çalışması bulamadık. Bu nedenle kendi gecikme
ölçümlerimizi PCB literatürüyle değil, mimarilerin kendi makalelerindeki mobil CPU ölçümleriyle
karşılaştırıyoruz (Bölüm 5).
