#import "../ortak.typ": *

// ---- Bu bolumun yardimcilari (sayilar S'den turetilir, elle yazilmaz) ----
#let _ort(s) = float(s.split(" ").at(0).replace(",", "."))
#let _sapma(s) = s.split("± ").at(1)
#let _virgul2(x) = {
  let k = int(calc.round(x * 100))
  str(calc.quo(k, 100)) + "," + (if calc.rem(k, 100) < 10 { "0" } else { "" }) + str(calc.rem(k, 100))
}
// Sayidan sonra gelen bulunma eki (-de/-da/-te/-ta), okunusa gore.
#let _ek-de(n) = {
  let d = calc.rem(n, 10)
  let o = calc.rem(calc.quo(n, 10), 10)
  let ek = if d == 0 { ("de", "da", "de", "da", "ta", "de", "ta", "te", "de", "da").at(o) } else {
    ("", "de", "de", "te", "te", "te", "da", "de", "de", "da").at(d)
  }
  str(n) + "’" + ek
}
#let _seedler(ks) = {
  let n = ks.map(k => int(k.slice(1)))
  (n.slice(0, -1).map(str) + (_ek-de(n.last()),)).join(", ", last: " ve ")
}
#let _acc-sirali = S.ana.sorted(key: r => _ort(r.acc))
#let _sapmalar = S.ana.map(r => _sapma(r.acc)).sorted(key: s => float(s.replace(",", ".")))
#let _ks = S.mcnemar.keys().sorted()
#let _bos = _ks.filter(k => S.mcnemar.at(k).len() == 0)
#let _dolu = _ks.filter(k => S.mcnemar.at(k).len() > 0)
#let _tekrar = {
  let d = (:)
  for k in _ks {
    for (a, b, p) in S.mcnemar.at(k) {
      let c = a + "–" + b
      d.insert(c, d.at(c, default: 0) + 1)
    }
  }
  d
}
#let _cok = _tekrar.pairs().filter(((c, n)) => n >= 2).map(((c, n)) => c)
#let _haric-n = S.mcnemar_haric.values().map(c => c.len()).sum(default: 0)
#let _hizli-dogru-anlamli = _ks.any(k => S.mcnemar.at(k).any(((a, b, p)) =>
  (a, b).contains(S.ozet.en_hizli) and (a, b).contains(S.ozet.en_dogru)))

= Sonuçlar <sec-sonuclar>

Bu bölümde altı modelin eğitim süreci, test kümesindeki sınıflandırma başarımı, sınıf bazında hataları, aralarındaki
farkların istatistiksel anlamlılığı, hız ve boyut ölçümleri ve Grad-CAM görselleri verilmektedir. Bütün
başarım değerleri orijinal test kümesinin #binlik(S.kume.test.toplam) kesimi üzerinde, fp32 ONNX
modellerinin tahminlerinden hesaplanmıştır (@sec-yontem). 44000020 kartının hariç tutulduğu duyarlılık
analizi Bölüm 5’te verilmektedir.

== Eğitim süreci

@fig-egitim, altı modelin epoch başına eğitim kaybını ve doğrulama doğruluğunu üç seed ortalaması
olarak göstermektedir. Bütün modeller hızla yakınsamaktadır: ilk epoch’ta doğrulama doğruluğu
%#S.egitim.ilk_val_min ile %#S.egitim.ilk_val_max arasındayken beşinci epoch’tan itibaren altı modelde de %98’in üzerindedir ve #S.egitim.epoch. epoch’ta %#S.egitim.son_val_min–#S.egitim.son_val_max aralığındadır. Eğitim kaybı
#S.egitim.son_kayip_min–#S.egitim.son_kayip_max değerinde durur; bu, etiket yumuşatmalı kaybın
ulaşabileceği alt sınıra (#S.egitim.kayip_taban) çok yakındır, yani modeller eğitim kümesini
neredeyse tamamen öğrenmiştir. Son epoch’larda doğrulama doğruluğu artık yükselmemekte, birkaç onda bir puan
dalgalanmaktadır. Yalnızca MobileNetV3-Large’da son beş epoch’ta yaklaşık 0,5 puanlık küçük bir düşüş
vardır; bu model doğrulamada da diğerlerinin biraz altında kalır ve test kümesinde de en düşük
doğruluğu verir. Diğer modellerde belirgin bir aşırı öğrenme (overfitting) belirtisi görülmez. Testte kullanılan ağırlıklar, en
yüksek doğrulama doğruluğunu veren epoch’tan alınmıştır (@tab-egitim); bu epoch model ve seed’e göre
#S.egitim.en_iyi_min. ile #S.egitim.en_iyi_max. arasındadır. `train.py` epoch başına yalnızca eğitim
kaybını ve doğrulama doğruluğunu kaydetmiştir; eğitim doğruluğu ve doğrulama kaybı kaydedilmediği için
çizilememiştir.

#figure(image("/rapor/final/sekiller/egitim_egrileri.png", width: 100%), placement: auto, caption: [Eğitim eğrileri: solda epoch başına eğitim kaybı (artırmalı eğitim kümesi, etiket yumuşatmalı; kesikli çizgi kaybın alt sınırı), sağda doğrulama doğruluğu. Çizgiler 3 seed ortalaması, gölgeler ± standart sapmadır; sağdaki yakın çekimde yalnızca ortalamalar çizilmiştir.]) <fig-egitim>

== Sınıflandırma başarımı

Üç seed üzerinden ortalama başarım değerleri @tab-dogruluk içinde verilmiştir. Altı modelin doğrulukları
dar bir aralıkta toplanmaktadır: en yüksek ortalama doğruluk #(S.ozet.en_dogru) modeline, en düşük
ortalama doğruluk #(_acc-sirali.first().model) modeline aittir ve ikisi arasındaki fark
#_virgul2(_ort(_acc-sirali.last().acc) - _ort(_acc-sirali.first().acc)) puandır. Sınıflar görece
dengeli olduğu için Precision, Recall ve Macro-F1 değerleri her modelde Accuracy değerine çok yakındır.

#figure(dogruluk-tablosu(), placement: auto, caption: [Test başarımı (orijinal test kümesi, #binlik(S.kume.test.toplam) kesim; 3 seed ortalaması ± standart sapma).]) <tab-dogruluk>

Accuracy için seed’ler arası standart sapmalar #_sapmalar.first()–#_sapmalar.last() puan
arasındadır. Bu değişkenlik, üst sıralardaki modeller arasındaki farklarla aynı büyüklüktedir; bu
nedenle sıralama seed’e göre değişmektedir. Seed başına doğruluklara bakıldığında seed 42’de ve
seed 44’te EfficientFormer-L1, seed 43’te ise ShuffleNetV2 birinci sıradadır. Sıralamanın alt ucu
ise daha kararlıdır: MobileNetV3-Large üç seed’de de en düşük, MobileNetV2 üç seed’de de sondan
ikinci doğruluğu vermiştir. Ortalamadaki küçük farkların anlamlı olup olmadığı
@sec-anlamlilik’te sınanmaktadır.

== Sınıf bazında sonuçlar

Her sınıfın recall değeri, üç seed ortalaması olarak aşağıda verilmiştir (@tab-recall). En zayıf sınıf, altı
modelin beşinde `short` sınıfıdır; yalnızca EfficientFormer-L1’de en düşük recall `mousebite`
sınıfındadır ve bu modelin `short` recall değeri diğer modellerinkinden yüksektir. En kolay sınıf
`pinhole` sınıfıdır: bütün modellerde en yüksek recall bu sınıftadır ve iki modelde %100’e ulaşır.

#figure(recall-tablosu(), caption: [Sınıf bazında recall (%), 3 seed ortalaması.]) <tab-recall>

Hataların hangi sınıflar arasında olduğunu görmek için seed 42 modellerinin karışıklık matrisleri
toplanmıştır; @fig-karisiklik bu toplamı gösterir. Altı modelin toplam #binlik(6 * S.kume.test.toplam) tahmininde 215
hata vardır. Hataların en kalabalık olduğu satır `short` sınıfıdır (64 hata) ve bu hatalar diğer beş
sınıfın hepsine dağılmıştır. En sık karışıklıklar şunlardır: mousebite→open (24) ve open→mousebite
(19), toplam 43 hatayla bütün hataların yaklaşık beşte biri; short→pinhole (21); spur→short (19) ve
short→open (17). Mousebite ve open kusurlarının ikisinde de izden bakır eksilir; aralarındaki fark, eksilmenin izi
tamamen kesip kesmediğidir. Spur ve short ise ikisi de fazladan bakırdır; komşu ize yaklaşan bir
çıkıntı kısa devreye benzeyebilir. Bunlar olası açıklamalardır; hataların bir kısmının etiket kaynaklı
olabileceği Bölüm 5’te tartışılmaktadır.

#figure(image("/rapor/final/sekiller/karisiklik_toplam.png", width: 70%), placement: auto, caption: [Altı modelin toplam karışıklık matrisi (seed 42, 6 × #binlik(S.kume.test.toplam) tahmin). Köşegen (doğru) gri; renk yalnızca hataları gösterir.]) <fig-karisiklik>

== Anlamlılık <sec-anlamlilik>

Model çiftleri arasındaki farklar her seed için ayrı ayrı kesin McNemar testiyle sınanmış ve 15 çiftin
p değerleri Holm yöntemiyle düzeltilmiştir @mcnemar1947 @holm1979. @fig-mcnemar, üç seed için
düzeltilmiş p değerlerini gösterir; örneğin seed 42’de en küçük düzeltilmiş p değeri 0,099’dur
(MobileNetV3-Large–EfficientFormer-L1).

#if _dolu.len() == 0 [
  Holm düzeltmesinden sonra hiçbir seed’de anlamlı fark gösteren model çifti yoktur.
] else [
  #if _bos.len() > 0 [Holm düzeltmesinden sonra seed #_seedler(_bos) hiçbir çift anlamlı değildir.]
  #for k in _dolu [
    #let c = S.mcnemar.at(k)
    Seed #_ek-de(int(k.slice(1))) #c.map(((a, b, p)) => [#a–#b (p = #p)]).join([, ], last: [ ve ])
    #if c.len() == 1 [çifti] else [çiftleri] anlamlıdır.
  ]
  #if _cok.len() == 0 [
    Bu çiftlerin hiçbiri başka bir seed’de anlamlı çıkmamıştır.
  ] else [
    Seed’lerin en az ikisinde anlamlı çıkan #if _cok.len() == 1 [çift] else [çiftler]:
    #_cok.join(", ", last: " ve ").
  ]
]
Seed 44’te EfficientFormer-L1 en yüksek, MobileNetV2 ile MobileNetV3-Large ise en düşük iki doğruluğu
vermiştir; bu seed’de anlamlı çıkan farklar sıralamanın iki ucu arasındadır.
#if _haric-n == 0 [
  44000020 kartından gelen kesimler hariç tutulduğunda ise hiçbir seed’de hiçbir çift anlamlı değildir.
] else [
  44000020 kartından gelen kesimler hariç tutulduğunda üç seed’de toplam #_haric-n anlamlı çift kalır.
]

#figure(image("/rapor/final/sekiller/mcnemar.png", width: 100%), placement: auto, caption: [Model çiftleri için kesin McNemar testinin Holm düzeltmeli p değerleri (her seed ayrı, 15 çift). Kırmızı ve kalın hücreler p < 0,05 (anlamlı), gri hücreler anlamlı olmayan çiftlerdir. Kısaltmalar: V1–V4-S MobileNetV1–MobileNetV4-Conv-S, EffF-L1 EfficientFormer-L1.]) <fig-mcnemar>

Sonuç olarak modeller arasındaki doğruluk farkları tutarlı biçimde anlamlı değildir. Anlamlı fark
bulunmaması modellerin eşit olduğunu kanıtlamaz; yalnızca bu test kümesiyle aradaki farkların
rastlantısal değişkenlikten ayırt edilemediğini gösterir. Bu nedenle modelleri karşılaştırırken
doğruluktan çok hız ve boyut belirleyici olmaktadır.

== Hız ve boyut

Parametre sayısı, model boyutu ve CPU çıkarım süresi aşağıda verilmiştir (@tab-verim). Ölçüm koşulları
@sec-hiz-protokol’da anlatılmıştır; süre ve FPS değerleri bir ön ölçümdür ve kesin ölçümden sonra
değişebilir. Model boyutu, fp32 ağırlıklar kullanıldığı için parametre sayısıyla orantılıdır.
#(S.ozet.en_hizli) hem en az parametreye hem de en kısa çıkarım süresine sahiptir;
EfficientFormer-L1 ise en büyük ve en yavaş modeldir. Parametre sayısı gecikmeyi tek başına
belirlememektedir: örneğin MobileNetV4-Conv-S, MobileNetV2’den biraz daha fazla parametreye sahip
olduğu hâlde ön ölçümde daha kısa sürede çalışmış, MobileNetV1 ise MobileNetV3-Large’dan az
parametreye sahip olduğu hâlde daha yavaş kalmıştır. Bu farkların olası nedenleri Bölüm 5’te
tartışılmaktadır.

#figure(verim-tablosu(), caption: [Model boyutu ve CPU çıkarım süresi (6 sınıflı model, fp32 ONNX). #onolcum #Hiz-notu; #S.threads iş parçacığı, tek görüntü; kesin ölçüm demo bilgisayarında yapılacak.]) <tab-verim>

Doğruluk ile gecikme arasındaki ilişki aşağıdaki şekilde görülmektedir (@fig-hiz). Ortalama değerlere ve ön ölçüme
göre MobileNetV1, MobileNetV2, MobileNetV3-Large ve MobileNetV4-Conv-S modellerinin her biri
ShuffleNetV2’den hem daha yavaş hem de daha az doğrudur. ShuffleNetV2 ile EfficientFormer-L1’in hata
çubukları ise üst üste binmektedir.
#if not _hizli-dogru-anlamli [
  #(S.ozet.en_hizli) ile #(S.ozet.en_dogru) arasındaki fark hiçbir seed’de anlamlı değildir
  (@sec-anlamlilik). Buna göre en hızlı model olan #(S.ozet.en_hizli), ortalama doğruluğu en yüksek model
  #(S.ozet.en_dogru) ile istatistiksel olarak ayırt edilemeyen bir doğruluğa yaklaşık
  #S.ozet.param_kat kat daha az parametreyle ve yaklaşık #S.ozet.hiz_kat kat daha kısa sürede (ön
  ölçüm) ulaşmaktadır.
] else [
  En hızlı model #(S.ozet.en_hizli), ortalama doğruluğu en yüksek model #(S.ozet.en_dogru) ile karşılaştırıldığında
  yaklaşık #S.ozet.param_kat kat daha az parametreye sahiptir ve yaklaşık #S.ozet.hiz_kat kat daha
  kısa sürede (ön ölçüm) çalışır; ancak aralarındaki doğruluk farkı en az bir seed’de anlamlıdır
  (@sec-anlamlilik).
]

#figure(image("/rapor/final/sekiller/dogruluk_gecikme.png", width: 80%), caption: [Doğruluk–gecikme ilişkisi (3 seed ortalaması ± standart sapma; gecikme #hiz-notu).]) <fig-hiz>

== Grad-CAM görselleştirmeleri

@fig-gradcam, @fig-gradcam-2 ve @fig-gradcam-3, her sınıftan rastgele seçilmiş ikişer test kesimi için seed 42
modellerinin Grad-CAM @selvaraju2017gradcam haritalarını gösterir. Bu 12 kesimin hepsi altı model tarafından doğru
sınıflanmıştır. Bütün modellerde haritaların en yoğun bölgesi çoğunlukla kusurun üzerinde ya da hemen
çevresindedir. Haritaların biçimi ise modelden modele değişmektedir. ShuffleNetV2 ve
EfficientFormer-L1, kusuru ve çevresini kapsayan geniş, yuvarlak bölgeler üretir. MobileNetV4-Conv-S
çoğu örnekte kusurun üzerinde çok dar bir noktaya odaklanır; ancak birkaç örnekte bu nokta kusurun
yanına kaymıştır. MobileNetV3-Large `pinhole` ve `mousebite` örneklerinde dar bir odak verirken iki
`copper` örneğinde ısı haritası kusurdan çok arka plana yayılmıştır. MobileNetV1’de bazı örneklerde
(ör. `pinhole`) kusurun kenarlarında birkaç ayrı sıcak nokta görülür. Grad-CAM, modelin kararında
etkili olan bölgeyi kabaca gösterir; haritaların dar ya da geniş olması tek başına bir modelin daha
iyi olduğu anlamına gelmez.

Şekillerdeki olasılıkların çoğunun %91–93 civarında toplanması bir belirsizlik işareti değildir. Eğitimde
kullanılan etiket yumuşatma (ε = 0,1) doğru sınıf için hedef olasılığı 0,9 + 0,1/6 ≈ 0,917 yapar
@muller2019labelsmoothing; model bu hedefe yaklaştıkça olasılıklar 1’e değil bu değere yakın çıkar.
Nitekim seed 42’de altı modelin doğru tahminlerinin yaklaşık %71’inde olasılık %90–94 aralığındadır.

#figure(image("/rapor/final/sekiller/gradcam_1.png", width: 100%), placement: auto, caption: [Seed 42 modellerinin Grad-CAM haritaları (1/3): copper ve mousebite sınıflarından rastgele seçilmiş ikişer test kesimi (satırlar) ve altı model (sütunlar). Hepsi doğru sınıflanmıştır; hücre başlığında tahmin ve olasılığı yazılıdır. MobileNetV3-L, MobileNetV4-S ve EffFormer-L1, MobileNetV3-Large, MobileNetV4-Conv-S ve EfficientFormer-L1’in kısaltmasıdır.]) <fig-gradcam>

#figure(image("/rapor/final/sekiller/gradcam_2.png", width: 100%), placement: auto, caption: [Seed 42 modellerinin Grad-CAM haritaları (2/3): open ve pinhole sınıflarından rastgele seçilmiş ikişer test kesimi. Hepsi doğru sınıflanmıştır; düzen @fig-gradcam ile aynıdır.]) <fig-gradcam-2>

#figure(image("/rapor/final/sekiller/gradcam_3.png", width: 100%), placement: auto, caption: [Seed 42 modellerinin Grad-CAM haritaları (3/3): short ve spur sınıflarından rastgele seçilmiş ikişer test kesimi. Hepsi doğru sınıflanmıştır; düzen @fig-gradcam ile aynıdır.]) <fig-gradcam-3>

Seed 42’de altı modelin de yanıldığı 9 test kesimi vardır; @fig-gradcam-hata bunların
8’inin Grad-CAM haritalarını gösterir. Bu örneklerde üç ayrı durum öne çıkmaktadır. Birincisinde altı model
aynı yanlış sınıfı yüksek olasılıkla seçer: örneğin `short` etiketli bir kesimde görüntüde yalnızca tek
başına duran bir bakır parçası vardır ve altı model de %91–92 olasılıkla `copper` der. İkincisi
44000020 kartından gelen kesimdir: görüntünün üzerine yeşil bir kutu ve sınıf adı çizilmiştir.
Üçüncüsünde kusur görüntü kenarına yakındır, kesim neredeyse boştur ve modeller kararsızdır (olasılıklar
%26–44); tahminler de modelden modele değişir. Bu örneklerin ayrıntılı incelemesi ve olası etiket
hataları Bölüm 5’te tartışılmaktadır.

#figure(image("/rapor/final/sekiller/gradcam_hatalar.png", width: 100%), placement: auto, caption: [Seed 42’de altı modelin de yanıldığı 9 test kesiminden 8’inin Grad-CAM haritaları. Düzen @fig-gradcam ile aynıdır; sol sütunda gerçek sınıf, hücre başlığında (kırmızı) yanlış tahmin ve olasılığı yazılıdır.]) <fig-gradcam-hata>

// Bolumun sekilleri bir sonraki bolume tasmasin.
#place.flush()
