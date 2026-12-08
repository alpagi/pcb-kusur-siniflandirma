#import "../ortak.typ": *

// ---- Bu bolumun yardimcilari (kendi sayilarimiz S'den gelir) ----
#let _r(m) = S.ana.find(r => r.model == m)
#let _sayi(s) = float(s.split(" ").at(0).replace(",", "."))
#let _hiz-sirasi = S.ana.sorted(key: r => _sayi(r.ms)).map(r => r.model)
#let _haric-sirali = S.haric.sorted(key: r => _sayi(r.acc))
#let _haric-n = S.mcnemar_haric.values().map(c => c.len()).sum(default: 0)
#let _kucuk(govde) = { set text(size: 8.5pt); set par(justify: false); govde }
#let _not(icerik) = align(left, text(size: 8pt, icerik))

= Tartışma <sec-tartisma>

== Doğruluk mu, hız mı?

Altı modelin ortalama doğrulukları birbirine çok yakındır ve aralarındaki farklar tutarlı biçimde
anlamlı değildir (@fig-mcnemar, @sec-anlamlilik). Sıralamanın seed’e göre değişmesi de bunu
desteklemektedir. Bu durumda DeepPCB kesimlerinde "hangi hafif mimari?" sorusunun cevabı doğruluktan
değil, hız ve boyuttan çıkmaktadır. Ön ölçüme göre #(S.ozet.en_hizli) en hızlı ve en küçük modeldir;
MobileNetV4-Conv-S ise ikinci en hızlı modeldir ve ortalama doğrulukta üçüncü sıradadır.
#(S.ozet.en_dogru) en yüksek ortalama doğruluğu vermiştir, ancak en büyük ve en yavaş modeldir:
#(S.ozet.en_hizli), ondan yaklaşık #S.ozet.param_kat kat daha az parametreyle ve yaklaşık
#S.ozet.hiz_kat kat daha kısa sürede (ön ölçüm) istatistiksel olarak ayırt edilemeyen bir doğruluğa
ulaşmaktadır. CPU üzerinde çalışacak bir muayene sistemi için bu sonuçlar ShuffleNetV2 ya da
MobileNetV4-Conv-S’yi öne çıkarmaktadır; bu yargı kesin hız ölçümünden sonra yeniden gözden
geçirilecektir.

ImageNet sıralaması da DeepPCB sıralamasını öngörmemektedir (@tab-mimari). ImageNet’te en düşük
doğruluğa sahip ShuffleNetV2 DeepPCB’de ilk ikidedir; ImageNet’te ikinci sıradaki MobileNetV3-Large
ise bizde son sıradadır. Bu, ikili ve büyük ölçüde yapay kusurlu görüntülerde doğruluğun tavana yakın
olmasıyla tutarlıdır.

== FLOPs ve gerçek gecikme

Ön ölçümde modellerin hızlıdan yavaşa sırası şöyledir: #_hiz-sirasi.join(", ") (@tab-verim). Bu sıra
büyük ölçüde işlem sayısını (MACs, @tab-mimari) izler ve mimarilerin kendi makalelerindeki mobil CPU
ölçümleriyle uyumludur. Apple M3 de bir ARM işlemci olduğundan bu ölçümler, PCB literatüründeki GPU
FPS değerlerinden daha uygun bir dış referanstır. EfficientFormer-L1 iPhone 12’nin sinir ağı
hızlandırıcısında (NPU) 1,6 ms ile "MobileNet hızında" çalışır; ancak aynı makalenin tablosuna göre
iPhone 12 CPU’sunda 11,5 ms sürer, MobileNetV2 ise 8,0 ms @li2022efficientformer. Yani
EfficientFormer’ın hız avantajı hızlandırıcıya özgüdür ve CPU’da geçerli değildir; bizim ön
ölçümümüzde en yavaş model olması bununla uyumludur. ShuffleNetV2 makalesi FLOPs’un hızın dolaylı
bir ölçütü olduğunu, bellek erişim maliyetinin de belirleyici olduğunu gösterir: Snapdragon 810’da tek
iş parçacığıyla, neredeyse aynı FLOPs’ta ShuffleNetV2 1× saniyede 24,4, 0,75 MobileNetV2 ise 15,9
görüntü işler @ma2018shufflenetv2. MobileNetV4 makalesinde Conv-S, Pixel 6 CPU’sunda 2,4 ms sürer;
aynı sütunda MobileNetV2 5,0 ms, MobileNetV1 6,1 ms görünür @qin2024mobilenetv4 (sütun başlığı
doğrudan okunamamış, sütun özetteki 2,4 ms değerinden eşleştirilmiştir). Bizdeki MobileNetV4-Conv-S <
MobileNetV2 < MobileNetV1 sırası da bu yöndedir. MobileNetV1’in MobileNetV3-Large’dan az parametreyle
daha yavaş olması da işlem sayısıyla açıklanabilir: MobileNetV1’in MACs değeri en yüksek ikinci
değerdir (@tab-mimari).

Tek ayrışma MobileNetV3-Large’dadır. Kendi makalesi bu modelin Pixel telefonlarda MobileNetV2’den
hızlı olduğunu bildirir (51 ms’ye karşı 64 ms) @howard2019mobilenetv3; bizim ön ölçümümüzde ise
MobileNetV3-Large (#_r("MobileNetV3-Large").ms ms) MobileNetV2’den (#_r("MobileNetV2").ms ms)
yavaştır. Olası bir açıklama, MobileNetV3’ün SE blokları ve h-swish aktivasyonunun ONNX Runtime CPU
çekirdeklerinde MobileNetV2’nin sade ReLU6 bloklarından daha az verimli çalışmasıdır; MobileNetV4
makalesi de SE bloklarının ve bazı aktivasyonların her donanımda iyi desteklenmediğini belirtir
@qin2024mobilenetv4. Bu açıklama ölçülmemiş bir hipotezdir ve kesin ölçümden sonra yeniden
değerlendirilmelidir.

== Hata analizi

Seed 42’de #binlik(S.kume.test.toplam) test kesiminin 94’ünde en az bir model yanılmış, bunların
9’unda altı modelin hepsi yanılmıştır; 46 kesimde ise yalnızca tek bir model hata yapmıştır. Hatalar
kartlara eşit dağılmamaktadır: 44000 grubunun kartları test kesimlerinin yaklaşık %12’sini (369
kesim) oluşturur, ama en az bir modelin yanıldığı kesimlerin yaklaşık %43’ü (40 kesim) bu gruptandır.
Hataların bir kısmı modellerden çok veriden kaynaklanıyor olabilir. Altı modelin de yanıldığı
kesimlerin bazılarında `short` etiketli kesimde yalnızca tek başına duran bir bakır parçası görülür ve
altı model de %91–92 olasılıkla `copper` der (@fig-gradcam-hata). Bu durum olası bir etiket hatasına
işaret eder; ancak etiketi bağımsız bir kaynakla doğrulamadığımız için yalnızca olasılık olarak
sunuyoruz. Kusurun görüntü kenarına yakın olduğu örneklerde ise kesim neredeyse boştur, modeller
kararsızdır (olasılıklar %26–44) ve tahminleri birbirinden farklıdır. Bütün hatalı kesimler Ek A’daki
hata galerisinde gösterilmektedir. Bu gözlemler, DeepPCB’de kalan yaklaşık %1’lik hatanın önemli bir
bölümünün mimari farklarından değil, veri ve etiket sorunlarından gelebileceğini düşündürmektedir.

== Veri kalitesi: 44000020 görüntüsü

DeepPCB test görüntüsü `group44000/44000/44000020_test.jpg` üzerine yeşil kutular ve sınıf adları
çizilmiştir; ikili olması gereken görüntüde renkli işaretler vardır. Veri setindeki 3.001 görüntü
dosyasının hepsini renk taramasıyla denetledik ve bu durum yalnızca bu görüntüde bulunmaktadır. Bu
görüntüden 9 test kesimi çıkar ve seed 42 modelleri bu kesimlerde toplam 54 tahminin 30’unda
yanılmıştır; MobileNetV3-Large 9 kesimin 9’unda da hata yapmıştır. Bu kesimlerden biri
@fig-gradcam-hata içinde, tamamı Ek A’da görülebilir.

Ana tablolar orijinal test kümesiyle verilmiştir; bu görüntünün hariç tutulduğu duyarlılık analizi
@tab-haric içindedir. Hariç tutulunca bütün modellerin doğruluğu artar ve en çok MobileNetV3-Large
kazanır. Sıralamanın iki ucunda küçük yer değişiklikleri olur: en yüksek ortalama
#(_haric-sirali.last().model), en düşük ortalama #(_haric-sirali.first().model) modeline geçer; bu
farklar seed’ler arası sapmalardan küçüktür.
#if _haric-n == 0 [Hariç tutulunca hiçbir seed’de hiçbir model çifti anlamlı değildir.] else [Hariç tutulunca üç seed’de toplam #_haric-n anlamlı çift kalır.]
İncelediğimiz yayınlarda bu bulgu geçmemektedir; DeepPCB’nin GitHub sorun (issue) sayfası
taranmadığı için bulguyu "bildiğimiz kadarıyla daha önce bildirilmemiş" olarak sunuyoruz.

#figure(haric-tablosu(), caption: [Duyarlılık analizi: 44000020 kartı hariç (3.131 kesim). 3 seed ortalaması ± standart sapma.]) <tab-haric>

== Literatürle karşılaştırma

Sonuçlarımız @tab-lit-karsilastirma içinde literatürdeki en yakın sayılarla yan yana verilmiştir. Görev
bakımından en yakın çalışma Sudeep-Samarth projesidir: onların MobileNetV2 sonucu (98,83) bizim
MobileNetV2 sonucumuzun (#_r("MobileNetV2").acc) yaklaşık bir standart sapma üzerindedir. Bu
projenin toplam kesim sayısı (8.046 + 1.967 = 10.013) bizim üç kümemizin toplamıyla aynıdır; yani iki
çalışma aynı kusur kümesini farklı ayrımlarla kullanmaktadır. Farklı test kümeleri ve tek koşu göz
önüne alınınca iki sonuç uyumludur. Ayrım bakımından ise Tang ve arkadaşları ile Kiobya ve
arkadaşları bizimle aynı resmi test görüntülerini kullanır, ama görev ve metrik farklıdır.

#figure(
  _kucuk(table(
    .._ayar, columns: (4.6cm, 2.2cm, 3.9cm, 2.5cm, 1fr),
    align: (left, left, left, left, center),
    table.hline(),
    _baslik([Çalışma], [Görev], [Veri ve ayrım], [Metrik], [Sonuç (%)]),
    table.hline(stroke: 0.5pt),
    ..S.ana.enumerate().map(((i, r)) => {
      let satir = ([Bu çalışma: #r.model],)
      if i == 0 {
        satir += (
          table.cell(rowspan: 6)[kesim sınıflandırması],
          table.cell(rowspan: 6)[DeepPCB, resmi test (500 görüntü, #binlik(S.kume.test.toplam) kesim)],
          table.cell(rowspan: 6)[Acc, 3 seed ort. ± std.],
        )
      }
      satir + (r.acc,)
    }).flatten(),
    table.hline(stroke: 0.5pt),
    [Sudeep-Samarth ‡ @sudeepsamarth_github], [kesim sınıflandırması], [DeepPCB, kart düzeyinde 80/20], [Acc, tek koşu], [98,83 (MobileNetV2)],
    [PCBVisionNet § @albalooshi2026pcbvisionnet], [görüntü/karo sınıflandırması], [DeepPCB, 1.050/225/225], [Acc], [98,27],
    [Tang ve ark. ‡ @tang2019deeppcb], [tespit], [DeepPCB, resmi 1.000/500], [mAP (IoU > 0,33)], [98,6],
    [Kiobya ve ark. @kiobya2024], [tespit], [DeepPCB, resmi 1.000/500], [mAP\@0.5:0.95], [78,4–79,5],
    table.hline(),
  )) + _not[‡ hakemsiz. § kaynak kendi içinde tutarsız (@tab-lit-sinif). Tespit satırlarının mAP değerleri sınıflandırma doğruluğuyla doğrudan karşılaştırılamaz.],
  placement: auto,
  caption: [Sonuçlarımızın literatürdeki en yakın çalışmalarla karşılaştırılması.],
) <tab-lit-karsilastirma>

Tablodaki doğruluk ve mAP değerleri iki farklı soruya verilen cevaplardır. Tespit mAP’i yerelleştirme
hatasını, sınıflandırma hatasını, yinelenen tespitleri, arka planı kusur sanmayı ve kaçırılan
kusurları tek bir sayıda birleştirir @bolya2020tide. Bizim kurulumumuzda kutular etiketlerden hazır
verildiği için bu hata türlerinden yalnızca sınıflandırma hatası ölçülür; diğerleri tanım gereği
sıfırdır. Buna ek olarak DeepPCB’nin resmi IoU eşiği 0,33’tür ve orijinal yöntem şablon görüntüyü de
kullanır, bizim sınıflandırıcımız ise yalnızca test görüntüsünden alınan kesimi görür. Bu nedenle
sayılarımız tespit sonuçlarından "daha iyi" diye okunamaz; yalnızca bir tespit sisteminin
sınıflandırma bileşeninin kabaca nereye kadar çıkabileceğini gösterir.

Kurulumumuz literatüre göre bazı yönlerden daha sıkı, bir yönden daha kolaydır. Daha sıkı olduğu
yönler şunlardır: resmi görüntü düzeyi ayrım korunmuştur, sonuçlar üç seed’in ortalaması ± standart
sapması olarak verilmiştir, model farkları kesin McNemar testi ve Holm düzeltmesiyle sınanmıştır, altı
model aynı koşullarda eğitilmiştir ve hız masaüstü GPU’sunda değil CPU üzerinde ONNX Runtime ile
ölçülmüştür. İncelediğimiz karşılaştırmaların çoğu tek koşuya dayanır ve anlamlılık testi içermez.
Daha kolay olduğu yön ise yerelleştirmenin yapılmamasıdır: tespit modelleri kusurun yerini de kendileri
bulmak zorundadır. Ayrıca yalnızca tek bir veri seti kullanılmıştır. Çalışmanın katkısı daha yüksek
bir sayı değil, bu öğelerin aynı çalışmada bir araya getirildiği daha temiz bir karşılaştırma
protokolüdür.
