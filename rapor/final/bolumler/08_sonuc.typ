#import "../ortak.typ": *

// En az parametreli model (sayilar.json'dan); "en küçük" ifadesi buna bağlı.
#let _en-kucuk = S.ana.sorted(key: r => float(r.params.replace(",", "."))).first().model

= Sonuç <sec-sonuc>

Altı hafif mimariyi DeepPCB kusur kesimlerinin sınıflandırılmasında aynı eğitim ve test koşullarında
karşılaştırdık. Resmi test kümesinde altı modelin ortalama doğruluğu yaklaşık %98,5–99,1 aralığındadır
(@tab-dogruluk) ve seed’ler arası sapmalar sıralamada komşu modeller arasındaki farklarla aynı büyüklüktedir.

Kesin McNemar testi ve Holm düzeltmesiyle yapılan karşılaştırmada doğruluk farkları tutarlı biçimde
anlamlı çıkmamıştır (@sec-anlamlilik). Bu nedenle bu görevde model seçimini doğruluk değil, hız ve
boyut belirlemektedir. Hız ölçümüne göre (#hiz-notu) #(S.ozet.en_hizli) en hızlı
#if _en-kucuk == S.ozet.en_hizli [ve en küçük ]modeldir ve en yüksek
ortalama doğruluğu veren #(S.ozet.en_dogru) ile ayırt edilemeyen bir doğruluğa yaklaşık
#S.ozet.hiz_kat kat daha kısa sürede ulaşmaktadır. Bu yargı kesin hız ölçümünden sonra yeniden
değerlendirilecektir.

Sonuçlarımız, görev bakımından en yakın kesim sınıflandırması sonucu olan hakemsiz Sudeep-Samarth
projesinin MobileNetV2 doğruluğuyla (%98,83 ‡) uyumludur @sudeepsamarth_github. Literatürün büyük bölümü ise tespit yapıp
mAP bildirdiği için bu sayılar doğruluğumuzla birebir karşılaştırılamaz (@tab-lit-karsilastirma).
Kalan yaklaşık %1’lik hatanın bir bölümü mimari farklarından çok veri ve etiket sorunlarından
gelebilir: bir test görüntüsünün üzerine kutu ve sınıf adları çizilmiştir ve bazı kesimlerde etiket
hatası olasılığı vardır. Bu görüntü hariç tutulduğunda bütün modellerin doğruluğu artar
(@tab-haric)#if S.mcnemar_haric.values().map(c => c.len()).sum(default: 0) == 0 [ ve hiçbir seed’de hiçbir model çifti anlamlı biçimde ayrışmaz].
