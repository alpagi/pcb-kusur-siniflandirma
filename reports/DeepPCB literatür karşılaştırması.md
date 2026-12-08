# Hafif sınıflandırıcılar DeepPCB literatürünün bandına oturuyor

**Özet.** İncelediğimiz yayınlarda DeepPCB neredeyse yalnızca **tespit** (detection) görevi için kullanılıyor ve sonuçlar mAP olarak veriliyor. Güncel YOLO türevleri **mAP@0.5'te %96–99,3**, daha katı mAP@0.5:0.95'te %65–86 aralığında toplanıyor. Veri setinin orijinal makalesindeki %98,6 ise daha gevşek bir eşikle (IoU > 0,33) hesaplanmış ([Tang ve ark., 2019](https://arxiv.org/abs/1902.06197)). Kesilmiş kusurların sınıflandırılması bu literatürde seyrek. Bulduğumuz kadarıyla DeepPCB üzerinde bildirilmiş üç sınıflandırma sonucu var: hakemsiz bir GitHub projesi (kart düzeyinde ayrım, MobileNetV2 %98,83), PCBVisionNet (farklı örnek birimi, %98,27) ve veri seti doğrulanamayan bir ResearchGate kaydı (%98,7). Bizim altı modelimiz, resmi test kümesinin 3.140 kesiminde 3 seed ortalamasıyla **%98,54–99,07 doğruluk** alıyor; yani bu bantla örtüşüyor. Ancak bu sayılar tespit mAP'i ile doğrudan karşılaştırılamaz: modellerimize kusur kutuları yer-gerçeği (ground-truth) etiketlerden hazır veriliyor ve yerelleştirme hatası tanım gereği sıfır. PKU-Market-PCB üzerinde bildirilen %99,3–100 gibi daha yüksek sınıflandırma sonuçları ise kesim düzeyinde rastgele ayrımdan geliyor; bu ayrımda aynı karttan kesimler hem eğitime hem teste düşebiliyor. Çalışmamızın literatüre göre daha sıkı olduğu yerler şunlar: resmi görüntü düzeyi ayrımın korunması, 3 seed, kesin McNemar + Holm anlamlılık testi ve CPU gecikmesi ölçümü. Daha kolay olduğu yer ise yerelleştirme yapmaması. İncelediğimiz PCB yayınlarında EfficientFormer'ı kullanan bir çalışma bulamadık; MobileNetV4 yalnızca dedektör omurgası olarak geçiyor. DeepPCB test görüntüsü 44000020 üzerindeki çizili kutular da incelediğimiz yayınlarda bildirilmemiş.

İşaretler (bütün tablolarda geçerli): **†** sayı yalnızca özet ya da arama sonucu parçasından (snippet) alındı, tam metin okunamadı. **‡** hakemli değil (ön baskı, GitHub ya da benzeri). **§** kaynağın kendi içinde tutarsız sayılar var (ayrıntısı metinde).

## Projenin kurulumu: karşılaştırmanın zemini

Karşılaştırmayı doğru kurabilmek için önce ne yaptığımızı açıkça yazalım. Altı ImageNet ön eğitimli model (MobileNetV1, MobileNetV2, MobileNetV3-Large, MobileNetV4-Conv-S, EfficientFormer-L1 ve ShuffleNetV2) **aynı koşullarda** ince ayarlandı. Ortak koşullar şunlar: aynı seed, 15 epoch, batch 64, AdamW + OneCycle (öğrenme oranı 1e-3), aynı veri artırma ve label smoothing 0,1. Her DeepPCB kusur kutusu ayrı bir örneğe çevrildi: kusuru ortalayan kare bir pencere kesildi (kenar = max(64, 1,6 × kutu kenarı)) ve 224×224'e büyütüldü. Böylece her kesim tek etiketli bir örnek oldu.

Resmi ayrım korundu. `test.txt` test kümesi oldu: 500 görüntü, **3.140 kesim**. `trainval.txt` görüntü düzeyinde %85/%15 bölündü: train 850 görüntü (5.814 kesim), val 150 görüntü (1.059 kesim). Bu sayede aynı kart görüntüsünden çıkan kesimler hiçbir zaman hem eğitimde hem testte yer almıyor. Kutular yer-gerçeği etiketlerinden geliyor; model **sınıflandırma** yapıyor, tespit yapmıyor.

Değerlendirme 3 seed (42, 43, 44) üzerinden ortalama ± standart sapma olarak verildi. Model çiftleri seed başına 15 çift için kesin McNemar testi ve Holm düzeltmesiyle karşılaştırıldı. Hiçbir çift 2 ya da 3 seed'de anlamlı çıkmadı. Yalnızca seed 44'te EfficientFormer-L1 iki modelden anlamlı biçimde ayrıldı: MobileNetV2 (p=0,040) ve MobileNetV3-L (p=0,014). 44000020 görüntüsü dışarıda bırakılınca hiçbir seed'de anlamlı çift kalmadı. Varılan sonuç: **doğruluk farkları tutarlı biçimde anlamlı değil; karşılaştırmayı hız ve boyut belirliyor.**

## DeepPCB tespit literatürü %96–99 mAP@0.5 bandında yığılıyor

DeepPCB, Tang, He, Huang ve Yang'ın 4 sayfalık arXiv ön baskısıyla tanıtıldı. Bulduğumuz kadarıyla bu makalenin hakemli bir yayını yok; sonraki çalışmalar da onu ön baskı olarak kaynak gösteriyor ([Tang ve ark., 2019](https://arxiv.org/abs/1902.06197); [Kiobya ve ark., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11300800/)).

Veri seti 1.500 görüntü çiftinden (şablon + test görüntüsü) ve 6 kusur türünden oluşuyor. Görüntüler doğrusal tarama yapan bir CCD kamerayla, milimetre başına yaklaşık 48 piksel çözünürlükte çekilmiş. 640×640 boyutunda kesilip şablonla hizalanmış ve aydınlatma etkisini gidermek için **ikili (siyah-beyaz) hâle getirilmiş**. Kusurların önemli bir kısmı elle eklenmiş yapay kusurlar; her görüntüde 3 ila 12 kusur var. README resmi ayrımı "1.000 eğitim, kalanı test" olarak tanımlıyor ve veri setinin yalnızca araştırma amacıyla kullanılabileceğini söylüyor ([DeepPCB README](https://raw.githubusercontent.com/tangsanli5201/DeepPCB/master/README.md)).

Orijinal yöntem şablonla test görüntüsünün farkını kullanıyor. Sonuç **%98,6 mAP ve %98,2 F-score, 62 FPS**. Ölçüm hangi donanımda yapıldı, metinde yazmıyor; yalnızca eğitimin bir Titan X üzerinde yapıldığı belirtiliyor. Önemli bir ayrıntı: resmi değerlendirmede bir tespitin doğru sayılması için IoU'nun **0,33'ten büyük** olması yeterli. Sonraki çalışmaların çoğu ise 0,5 eşiğini kullanıyor ([Tang ve ark., 2019, ar5iv](https://ar5iv.labs.arxiv.org/html/1902.06197)).

**Tablo 1. DeepPCB üzerinde tespit sonuçları (önerilen modeller, yayımlandığı biçimde)**

| # | Çalışma (yayın yeri, yıl) | Model | DeepPCB ayrımı | mAP@0.5 | mAP@0.5:0.95 | Hız (donanım) |
|---|---|---|---|---|---|---|
| 1 | Tang ve ark. (arXiv, 2019) ‡ | GPP, şablon farkı | resmi 1.000/500 | 98,6 (IoU > 0,33) | – | 62 FPS (donanım belirtilmemiş) |
| 2 | Du ve ark. (*Electronics*, 2023) § | YOLO-MBBi (YOLOv5s) | belirsiz; 3 rastgele ayrımın ortalaması | 99,0 | – | 69,5 FPS (RTX 3060) |
| 3 | Kiobya ve ark. (*Sci. Rep.*, 2024) | Cascade R-CNN R50 + ACASEM | **resmi 1.000/500** | tek değer verilmemiş | 78,4 (640) / 79,5 (800) | FPS yok (V100 / RTX 3080) |
| 4 | Liu ve ark. (*Sensors*, 2024) | YOLO-BFRV (YOLOv8) | belirtilmemiş | 98,6 ("mAP", türü belirtilmemiş) | – | 2,9 M parametre |
| 5 | Lin ve ark. (*Eng. Reports*, 2025) † | Optimize YOLOv5s | bilinmiyor | 99,1 | – | bilinmiyor |
| 6 | Song ve ark. (*Electronics*, 2025) | YOLO-HDEW (YOLOv8) | belirtilmemiş | 98,9 | 80,1 | DeepPCB için yok |
| 7 | Elsharkawy (*Sci. Rep.*, 2025) § | YOLOv11-PCB | rastgele 80/10/10, "3.600 görüntü" | 98,9 | 81,0 | 227,2 FPS (2× RTX 3070) |
| 8 | Chen, Ke, Meng (*Sci. Rep.*, 2025) § | MS-YOLO (YOLOv10n) | belirtilmemiş | 96,4 (tablo) / 97,7 (metin) | 68,5 | 164 FPS, 4,7 M (RTX 4070) |
| 9 | Zhong ve ark. (*Symmetry*, 2026) | YOLO-SAM (YOLOv8n) | rastgele ≈ 8:1:1 | 99,22 ± 0,28 (5 koşu) | 80,12 ± 0,58 | DeepPCB için yok |
| 10 | Edula ve ark. (arXiv, 2026) ‡ | YOLOv9e + RefDiffNet | "yayımlandığı gibi" (resmi ayrım adıyla anılmıyor) | 99,3 | 86,1 | verilmemiş |
| 11 | Yuan ve ark. (*Symmetry*, 2024) | LW-YOLO (YOLOv8 + FasterNet) | belirtilmemiş | 95,2 | – | 138,1 FPS (RTX 2080 Ti ortamı) |
| 12 | PeerJ CS cs-3243 (2025) † | YOLOv8n + MobileNetV4 (temel model) | bilinmiyor | 95,4 | – | 72 FPS, 5,7 M |

Kaynaklar: [1](https://ar5iv.labs.arxiv.org/html/1902.06197), [2](https://www.mdpi.com/2079-9292/12/13/2821), [3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11300800/), [4](https://pmc.ncbi.nlm.nih.gov/articles/PMC11436030/), [5](https://onlinelibrary.wiley.com/doi/full/10.1002/eng2.13117), [6](https://www.mdpi.com/2079-9292/14/17/3383), [7](https://pmc.ncbi.nlm.nih.gov/articles/PMC12663553/), [8](https://pmc.ncbi.nlm.nih.gov/articles/PMC12534475/), [9](https://www.mdpi.com/2073-8994/18/11/1836), [10](https://arxiv.org/html/2606.00852), [11](https://www.mdpi.com/2073-8994/16/4/418), [12](https://peerj.com/articles/cs-3243/).

Tablodaki tutarsızlıklar (§):

- **YOLO-MBBi:** Makaledeki ayrım cümlesi bozuk ("1200 images ... in the training set, 150 ... in each of the training and testing sets"). Resmi 1.000/500 ayrımı değil ([Du ve ark., 2023](https://www.mdpi.com/2079-9292/12/13/2821)).
- **YOLOv11-PCB:** Tablo 9, 300. epoch için %97,7 veriyor; Tablo 8'de aynı değer %98,9. "3.600 görüntü" sayısı da 1.500 çiftle uyuşmuyor ve makalede açıklanmıyor ([Elsharkawy, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12663553/)).
- **MS-YOLO:** Metin %97,7 mAP@0.5 ile "bütün YOLO serisini geçtiğini" söylüyor. Kendi tablosu ise 96,4 veriyor; bu değer YOLOv5n'in 97,5'inin altında ([Chen ve ark., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12534475/)).
- **YOLO-BFRV:** "mAP"in mAP@0.5 mi olduğu belirtilmemiş ([Liu ve ark., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11436030/)).
- **Lin ve ark. (2025):** Yalnızca özet ve arama sonucu okunabildi (Wiley 403 hatası verdi). Aynı kaynağa göre temel YOLOv7 DeepPCB'de 98,1 almış ([Lin ve ark., 2025](https://onlinelibrary.wiley.com/doi/full/10.1002/eng2.13117)).

Bu tablodan üç sonuç çıkıyor:

**1. Ayrım protokolleri dağınık.** Orijinal makale dışında, incelediğimiz çalışmalardan yalnızca Kiobya ve ark. resmi 1.000/500 ayrımını açıkça kullanıyor. Diğerleri rastgele 8:1:1 ya da 80/10/10 ayrımı kullanıyor veya ayrımı hiç yazmıyor ([Kiobya ve ark., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11300800/)). Rastgele ayrımlar da görüntü düzeyinde yapılıyor, yani bir görüntünün kusurları bölünmüyor. Ancak test kümeleri resmi 500 görüntüden farklı. Bu yüzden makaleler arası farkların bir kısmı test kümesi farkından geliyor olabilir.

**2. Aynı temel model farklı makalelerde çok farklı skor alıyor.** YOLOv8'in DeepPCB'deki mAP@0.5 değeri bir makalede **92,6**, diğerlerinde **94,7**, **97,1** ve **99,05** ([Song ve ark., 2025](https://www.mdpi.com/2079-9292/14/17/3383); [Chen ve ark., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12534475/); [Edula ve ark., 2026](https://arxiv.org/html/2606.00852); [Zhong ve ark., 2026](https://www.mdpi.com/2073-8994/18/11/1836)). Faster R-CNN için de mAP@0.5 değerleri 82,9 ile 95,3 arasında değişiyor ([Song ve ark., 2025](https://www.mdpi.com/2079-9292/14/17/3383); [Edula ve ark., 2026](https://arxiv.org/html/2606.00852)). Uygulama ve eğitim ayrıntıları, mimari farklarından daha büyük bir etki yaratıyor gibi görünüyor. Bu durum, projede bütün modelleri tek ve aynı eğitim düzeniyle eğitme kararını destekliyor.

**3. mAP@0.5 doyuma yakın.** YOLO-SAM'ın YOLOv8n'e göre kazancı 0,17 puan (99,22'ye karşı 99,05), oysa standart sapmalar 0,28–0,32 ([Zhong ve ark., 2026](https://www.mdpi.com/2073-8994/18/11/1836)). Yani kazanç, koşudan koşuya oluşan oynamadan küçük. Kiobya ve ark. çalışmaların çoğunun yalnızca IoU = 0,5'teki mAP'e baktığını eleştiriyor. Elsharkawy de mAP@0.5 değerlerinin "closely clustered" olduğunu söylüyor ve bu yüzden mAP@0.5:0.95'i öne çıkarıyor ([Kiobya ve ark., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11300800/); [Elsharkawy, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12663553/)). Kiobya ve ark. ayrıca ResNet50'nin DeepPCB'de ResNet101'i geçtiğini bildiriyor. Silva ve ark.'nın (2019) da DeepPCB'de sığ modellerin iyi çalıştığını gözlemlediğini aktarıyorlar; gerekçe görüntülerin karmaşık doku ve renk bilgisi taşımaması. Silva ve ark.'nın özgün metnini okumadık, bu bilgi Kiobya ve ark.'nın aktarımına dayanıyor.

İncelediğimiz kaynaklarda DeepPCB için "doygun" (saturated) kelimesini açıkça kullanan hakemli bir yayın yok. Doyum, burada bildirilen sayılardan çıkardığımız bir yorum.

Sınıf bazında tablo karışık. Tang ve ark.'nın Faster R-CNN temel modelinde en düşük AP **short** sınıfında (95,4). YOLOv11-PCB'de de en düşük sınıf short (97,8) ([Tang ve ark., 2019](https://ar5iv.labs.arxiv.org/html/1902.06197); [Elsharkawy, 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12663553/)). Öte yandan YOLO-MBBi'de en düşük sınıf copper (98,3); short ikinci sırada (98,8). Tang ve ark.'nın kendi modelinde de en düşük sınıf spur (98,2) ([Du ve ark., 2023](https://www.mdpi.com/2079-9292/12/13/2821)). Bizim modellerimizin çoğunda da en zayıf sınıf short. Bu, bazı tespit çalışmalarıyla aynı yönde bir bulgu; ancak literatürde genel bir kural olarak geçerli değil.

## Kesim sınıflandırması literatürde seyrek ve protokolleri dağınık

Tespit literatürünün aksine, kesilmiş PCB kusurlarını sınıflandıran çalışmalar az. Var olanlar da örnek birimi, veri seti ve ayrım protokolü bakımından birbirinden çok farklı.

**Tablo 2. PCB kusur sınıflandırması bildiren çalışmalar**

| Çalışma | Veri / birim | Ayrım | Model | Accuracy | Diğer | Karşılaştırılabilirlik |
|---|---|---|---|---|---|---|
| Sudeep-Samarth, GitHub ‡ | DeepPCB; kusur kutusu + %15 pay, 224×224; 10.013 kesim | **kart düzeyinde 80/20, kesmeden önce** (resmi ayrım değil) | MobileNetV2 (ön eğitimli) / özel CNN | 98,83 / 98,07 | Macro-F1 98,88 / 98,16 | Yüksek (protokol benzer) ama hakemsiz |
| Albalooshi & Qader, PCBVisionNet (*Computation*, 2026) § | DeepPCB; bütün görüntü ya da karo, 512×512 girdi; tek etiketin nasıl çıkarıldığı açık değil | 1.050/225/225 (resmi 1.000/500 değil) | PCBVisionNet / EfficientNet-B0 / MobileNetV3 / ResNet50 | 98,27 / 95,96 / 95,91 / 90,86 | F1 98,39; 2,61 M parametre | Orta–düşük (farklı birim) |
| ResearchGate kaydı 398473411 † | belirsiz; 6 kusur + "kusursuz" sınıfı; sınıflar arasında "missing hole" geçiyor | doğrulanamadı | özel CNN (ResNet50, VGG16 ile karşılaştırılmış) | 98,7 | – | Doğrulanamadı |
| Huang & Wei (arXiv, 2019) § | PKU-Market-PCB; kutu kesimi 64×64; 1.148 test kesimi | yöntem açıklanmamış | küçük DenseNet tarzı CNN | ort. 97,74 (sınıf bazında, recall anlamında) | – | Düşük (farklı veri seti) |
| Asuti ve ark., TRIBRID (Research Square, 2026) ‡ | PKU-Market-PCB; 2.953 kesim, 224×224 | **kesim düzeyinde rastgele 70:15:15** (443 test) | TRIBRID-MobileNetV3 / MobileNetV3 / ResNet18 / EfficientNet-B0 | 100,00 / 99,32 / 99,77 / 99,77 | – | Düşük (sızıntı riski) |
| PCBVisionNet, diğer veriler § | PKU 512×512 / HRIPCB karoları | görüntü düzeyinde 70/15/15 / karolama **sonrası** tabakalı ayrım | PCBVisionNet | 97,12 / 97,14 | – | Düşük |
| IET J. Eng. 2018 † | PKU benzeri yama girdisi (DeepPCB değil) | bilinmiyor | CNN | 89,89 | – | Doğrulanamadı |

Kaynaklar: [Sudeep-Samarth](https://github.com/Sudeep-Samarth/PCB-Defect-Inspection), [PCBVisionNet](https://www.mdpi.com/2079-3197/14/8/168), [ResearchGate](https://www.researchgate.net/publication/398473411_Deep_Learning_Based_Automated_Defect_Classification_in_PCB_Manufacturing_Using_CNNs), [Huang & Wei](https://ar5iv.labs.arxiv.org/html/1901.08204), [TRIBRID](https://assets-eu.researchsquare.com/files/rs-10433184/v1_covered_343766e2-7b3d-432a-81a3-374eeeaad3a6.pdf), [IET](https://digital-library.theiet.org/doi/10.1049/joe.2018.8279).

**Protokolü bize en yakın çalışma hakemsiz bir GitHub projesi.** Bu projede DeepPCB kusurları kutunun çevresine %15 pay bırakılarak kesilmiş ve 224×224'e getirilmiş. Ayrım, kesmeden önce kart düzeyinde 80/20 olarak yapılmış. Ön eğitimli MobileNetV2 **%98,83 accuracy ve 98,88 Macro-F1** almış ([Sudeep-Samarth, GitHub](https://github.com/Sudeep-Samarth/PCB-Defect-Inspection)). Bizim MobileNetV2 sonucumuz 98,68 ± 0,14; neredeyse aynı.

Kendi hesabımıza göre bu projenin toplam kesim sayısı (8.046 + 1.967 = 10.013) bizim train + val + test toplamımızla (5.814 + 1.059 + 3.140 = 10.013) birebir aynı. Bu, iki çalışmanın DeepPCB'deki aynı kusur kümesini kullandığını, yalnızca ayrımın farklı olduğunu düşündürüyor. Onların test kümesi rastgele seçilmiş %20'lik bir kart dilimi; bizimki resmi 500 görüntü. Projede doğrulama kümesinden de söz edilmiyor. Yine de iki bağımsız çalışmanın %98,7–98,8 civarında buluşması, hafif CNN'lerin DeepPCB kesimlerinde yaklaşık %98,5–99 aldığının tekrarlanabilir bir sonuç olduğunu gösteriyor.

**PCBVisionNet DeepPCB'de sınıflandırma sonucu veren tek hakemli yayın.** Ancak örnek birimi bizimkinden farklı. Makale DeepPCB görüntülerini kusur kesmeden kullanıyor ve hem "görüntü düzeyi" hem "yama düzeyi" sınıflandırmadan söz ediyor. 640×640 görüntülerin 512×512 girdiye nasıl çevrildiği ve birden çok kusur türü içeren bir görüntüye tek etiketin nasıl verildiği açıklanmıyor ([Albalooshi & Qader, 2026](https://www.mdpi.com/2079-3197/14/8/168)).

Makalede üç sorun var:

- Şekil 3'ün altyazısı DeepPCB doğruluğunu **%98,67** veriyor; Tablo 2 ve metin **%98,27** diyor.
- Yazarlar üç koşuyla anlamlılık iddia ediyor ama standart sapma vermiyor.
- Kullanılan 1.050/225/225 ayrımı "standart protokol" olarak sunuluyor; oysa DeepPCB'nin resmi ayrımı 1.000/500.

Aynı tabloda MobileNetV3'ün DeepPCB'de **%95,91** aldığı görülüyor; bizim MobileNetV3-L sonucumuz %98,54. Bu fark eğitim kalitesine bağlanamaz, çünkü örnek birimleri tamamen farklı.

**PKU-Market-PCB üzerinde daha yüksek sayılar var, ama protokol daha gevşek.** TRIBRID ön baskısı 693 karttan çıkan 2.953 kesimi kesim düzeyinde rastgele 70:15:15 böldü ve 443 kesimlik bir testte %99,32–100 bildirdi. Makalede sızıntı (leakage) tartışılmıyor ([Asuti ve ark., 2026](https://assets-eu.researchsquare.com/files/rs-10433184/v1_covered_343766e2-7b3d-432a-81a3-374eeeaad3a6.pdf)). PCBVisionNet de HRIPCB karolarını karoladıktan sonra bölüyor. PKU veri setinin kendi makalesi ise ayrımın nasıl yapıldığını ve veri artırmanın ayrımdan önce mi sonra mı uygulandığını yazmıyor. Ayrıca makaledeki sınıf bazında test sayılarının toplamı (1.132), verilen toplamla (1.148) tutmuyor ([Huang & Wei, 2019](https://ar5iv.labs.arxiv.org/html/1901.08204)).

Bu çalışmalar bizimle şu noktalarda ayrılıyor:

- görüntüler renkli (DeepPCB ikili);
- sınıflar farklı (pinhole yerine "missing hole");
- kesimler sıkı kutu kesimi (bizde 1,6× bağlam penceresi var);
- test kümeleri küçük (443–1.148 kesim; bizde 3.140).

Bu nedenle PKU sonuçları bizim modellerimizin "geride kaldığına" kanıt sayılamaz. Yalnızca bağlam olarak sunulmalı.

**Aynı karttan kesimlerin sızıntısını açıkça tartışan hakemli bir PCB yayını bulamadık.** Bu konuyu açıkça ele alan tek kaynak yine Sudeep-Samarth projesi. Proje, kesimler rastgele bölünürse aynı kartın ışık ve lehim maskesi ipuçlarının teste taşınacağını yazıyor ([GitHub](https://github.com/Sudeep-Samarth/PCB-Defect-Inspection)).

Genel makine öğrenmesi literatürü bu riski iyi belgeliyor:

- Dijital patolojide aynı denekten gelen karolar hem eğitime hem doğrulamaya düşünce skorlar **%41'e kadar** şişebiliyor ([Bussola ve ark., 2021](https://arxiv.org/abs/1909.06539)).
- Kapoor ve Narayanan, "eğitim ve test örneklerinin bağımsız olmaması" durumunu (L3.2) sızıntı türlerinden biri olarak sınıflandırıyor. Çalışmalarında 17 alanda toplam 294 makaleyi etkileyen sızıntının belgelendiğini gösteriyorlar ([Kapoor & Narayanan, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)).

PCB verisinde rastgele kesim ayrımı ile görüntü düzeyi ayrım arasındaki doğruluk farkını ölçen bir çalışma bulamadık.

## Sonuçlarımız literatürün yanında: aynı bant, farklı soru

Aşağıdaki tablo kendi sonuçlarımızı literatürdeki en yakın sayılarla yan yana koyuyor. Son sütun her satırın bizimle ne ölçüde karşılaştırılabileceğini özetliyor. Kalın yazılan "Bu çalışma" satırları kendi sonuçlarımız: test accuracy, orijinal test kümesi (3.140 kesim) / 44000020 hariç (3.131 kesim) / Macro-F1 (orijinal), 3 seed ortalaması ± standart sapma.

**Tablo 3. Sonuçlarımızın literatürle karşılaştırılması**

| Çalışma | Görev | Veri ve ayrım | Metrik | Sonuç | Bizimle karşılaştırılabilirlik |
|---|---|---|---|---|---|
| **Bu çalışma: MobileNetV1** | GT kutusundan kesim sınıflandırması | DeepPCB, resmi test (500 görüntü) | Acc / Acc (44000020 hariç) / Macro-F1 | **98,84 ± 0,08 / 98,94 ± 0,04 / 98,82 ± 0,07** | – |
| **Bu çalışma: MobileNetV2** | 〃 | 〃 | 〃 | **98,68 ± 0,14 / 98,79 ± 0,15 / 98,67 ± 0,15** | – |
| **Bu çalışma: MobileNetV3-Large** | 〃 | 〃 | 〃 | **98,54 ± 0,08 / 98,80 ± 0,08 / 98,54 ± 0,07** | – |
| **Bu çalışma: MobileNetV4-Conv-S** | 〃 | 〃 | 〃 | **98,91 ± 0,07 / 99,11 ± 0,10 / 98,89 ± 0,06** | – |
| **Bu çalışma: ShuffleNetV2** | 〃 | 〃 | 〃 | **99,00 ± 0,08 / 99,16 ± 0,08 / 99,01 ± 0,07** | – |
| **Bu çalışma: EfficientFormer-L1** | 〃 | 〃 | 〃 | **99,07 ± 0,13 / 99,13 ± 0,13 / 99,08 ± 0,13** | – |
| Sudeep-Samarth ‡ | kesim sınıflandırması | DeepPCB, kart düzeyinde 80/20 | Acc / Macro-F1 | MobileNetV2 98,83 / 98,88; özel CNN 98,07 / 98,16 | **En yakın.** Görev ve veri aynı. Test kümesi, kesim payı ve tek koşu farklı; hakemsiz |
| PCBVisionNet § | görüntü/karo sınıflandırması | DeepPCB, 1.050/225/225 | Acc / F1 | 98,27 / 98,39; MobileNetV3 95,91 | Orta–düşük. Örnek birimi ve ayrım farklı |
| ResearchGate 398473411 † | kesim sınıflandırması (+ kusursuz sınıfı) | doğrulanamadı | Acc | 98,7 | Doğrulanamadı |
| TRIBRID ‡ | kesim sınıflandırması | PKU, kesim düzeyinde rastgele | Acc | MobileNetV3 99,32; TRIBRID 100,00 | Düşük. Farklı veri, sızıntı riski |
| Huang & Wei § | kesim sınıflandırması | PKU, ayrım belirsiz, 64×64 | ort. sınıf recall'u | 97,74 | Düşük |
| Tang ve ark. ‡ | tespit (şablon + test) | DeepPCB, resmi 1.000/500 | mAP (IoU > 0,33) / F-score | 98,6 / 98,2 | **Doğrudan değil.** Farklı görev ve metrik; ayrım aynı |
| Kiobya ve ark. | tespit | DeepPCB, resmi 1.000/500 | mAP@0.5:0.95 | 78,4–79,5 | Doğrudan değil. Ayrım aynı, metrik çok daha katı |
| YOLO tabanlı modeller (Tablo 1) | tespit | çoğunlukla rastgele ya da belirtilmemiş | mAP@0.5 | 96,4–99,3 | Doğrudan değil. Farklı görev, metrik ve test kümesi |

Kaynaklar: [Sudeep-Samarth](https://github.com/Sudeep-Samarth/PCB-Defect-Inspection), [PCBVisionNet](https://www.mdpi.com/2079-3197/14/8/168), [ResearchGate](https://www.researchgate.net/publication/398473411_Deep_Learning_Based_Automated_Defect_Classification_in_PCB_Manufacturing_Using_CNNs), [TRIBRID](https://assets-eu.researchsquare.com/files/rs-10433184/v1_covered_343766e2-7b3d-432a-81a3-374eeeaad3a6.pdf), [Huang & Wei](https://ar5iv.labs.arxiv.org/html/1901.08204), [Tang ve ark.](https://ar5iv.labs.arxiv.org/html/1902.06197), [Kiobya ve ark.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11300800/).

**Bu tablo okunurken akılda tutulması gereken en önemli nokta: "%99 accuracy" ile "%98,6 mAP" iki farklı soruya verilen cevaplar.** Tespit mAP'i birkaç hata türünü tek sayıda birleştirir: yerelleştirme hatası, sınıflandırma hatası, yinelenen tespit, arka planı kusur sanma ve kaçırılan nesne. TIDE çerçevesi bu hataları altı türe ayırır ve mAP'ten hata türlerini çözmenin zor olduğunu vurgular ([Bolya ve ark., 2020](https://ar5iv.labs.arxiv.org/html/2008.08115)).

Bizim kurulumumuz bu hata türlerinden yalnızca birini ölçüyor: **sınıflandırma** hatasını. Kutular hazır verildiği için ("oracle localization") yerelleştirme, arka plan, yinelenen tespit ve kaçırma hataları tanım gereği sıfır. Buna metrik farkları da ekleniyor:

- mAP güven eşiği üzerinden hesaplanan bir alan ölçüsü; accuracy ise tek bir karar noktasında ölçülüyor.
- DeepPCB'nin resmi IoU eşiği 0,33; YOLO çalışmalarınınki 0,5 ya da 0,5:0,95.
- Orijinal DeepPCB yöntemi şablon görüntüyü de kullanıyor; bizim sınıflandırıcımız yalnızca test görüntüsünden alınan kesimi görüyor.

Bu yüzden bizim sayılarımız tespit sonuçlarından "daha iyi" diye okunamaz. Söylenebilecek olan şu: kutular kusursuz verildiğinde altı hafif sınıflandırıcı kusur türünü %98,5–99,1 doğrulukla ayırt ediyor; bu da bir tespit sisteminin sınıflandırma bileşeninin kabaca nereye kadar çıkabileceğini gösteriyor.

Bu kısıtla birlikte bile bazı karşılaştırmalar anlamlı:

1. **Ayrım bakımından** Tang ve ark. ile Kiobya ve ark. bizimle aynı resmi test kümesini kullanıyor. Yani test görüntüleri aynı; ama görev ve metrik farklı.
2. **Görev bakımından** en yakın çalışma Sudeep-Samarth. Onların MobileNetV2 sonucu (98,83) bizim MobileNetV2'mizin (98,68 ± 0,14) yaklaşık bir standart sapma üzerinde. Farklı test kümeleri ve tek koşu göz önüne alınınca iki sonuç uyumlu sayılır.
3. **Tutarlılık bakımından** tespit literatüründe sonuçlar doyuma yakın, iyileşmeler koşular arası oynamadan küçük ([Zhong ve ark., 2026](https://www.mdpi.com/2073-8994/18/11/1836)). Bizim modellerimiz arasındaki farklar da çoğu seed'de McNemar ile anlamlı değil. İki bulgu aynı tabloyu gösteriyor: DeepPCB'de doğruluk, mimarileri birbirinden ayırmak için zayıf bir ölçüt.

## Hafif mimariler PCB'de çoğunlukla dedektör omurgası olarak görünüyor

PCB literatüründe "hafif" model denince çoğunlukla YOLO ya da DETR türü bir dedektörün omurgasının MobileNetV3, GhostNet, ShuffleNetV2, PP-LCNet ya da FasterNet ile değiştirilmesi kastediliyor. Bu çalışmaların çoğu PKU-Market-PCB'yi ya da kendi fabrika verisini kullanıyor; DeepPCB ikincil kalıyor.

Örnekler:

- **LDLFModel (YOLOv7 tabanlı, PKU):** Omurga karşılaştırmasında sonuçlar şöyle: ShuffleNetV2 %94,9 mAP (5,8 M parametre), MobileNetV3-Small %97,4 (3,6 M), PP-LCNet %95,3 (4,2 M). Yazarlar MobileNetV3-Small'u seçmiş; son model 5,6 M parametre, 12,7 ms ve %99,0 mAP ([Wang ve ark., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12736545/)).
- **YOLOv4-MN3 (fabrika verisi):** MobileNetV3 omurgası %97,26 mAP, MobileNetV2 omurgası %94,95 mAP alıyor. FPS farkı yalnızca 0,13 (57,12'ye karşı 56,99, RTX 3080). Makalenin Tablo 3 ve Tablo 4'ü kendi içinde tutarsız ([Liao ve ark., 2021](https://www.mdpi.com/2076-3417/11/24/11701/htm)).
- **PLOS ONE çalışması (PKU):** GhostNet parametreleri yaklaşık %41, FLOPs'u yaklaşık %44 azaltıyor ama **FPS değişmiyor** (5,1'den 5,0'a; RTX 2060 için tuhaf derecede düşük değerler, makalede böyle yazıyor) ([Yu ve ark., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12007705)).

**MobileNetV4** PCB literatüründe yalnızca dedektör omurgası ya da temel model olarak geçiyor. MicroDETR'de RT-DETR-MobileNetV4 temel modeli RTX 4090'da 201 FPS'e ulaşıyor. Bu değer, daha fazla parametreye sahip RT-DETR-r18'in 237,1 FPS'inden düşük. Aynı makalede RT-DETR-r18'in FPS'i bir tabloda 237,1, başka bir tabloda 153,2 olarak geçiyor ([Hu ve ark., 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13319737/)). YOLOv8n + MobileNetV4'ün DeepPCB'de %95,4 mAP@0.5 aldığı yalnızca bir özetten biliniyor † ([PeerJ CS cs-3243](https://peerj.com/articles/cs-3243/)). YOLO-SUMAS'ın kesin sayıları da görülemedi † ([PMC12113754](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12113754/)).

**EfficientFormer'ı** sınıflandırıcı ya da omurga olarak kullanan bir PCB kusur çalışmasına incelediğimiz yayınlarda rastlamadık. Bu arama tek bir genel web aramasıyla sınırlıydı; IEEE Xplore ve Scopus doğrudan taranmadı. Kesilmiş PCB kusurlarında ShuffleNetV2, MobileNetV1 ya da MobileNetV4 ile sınıflandırma doğruluğu bildiren hakemli bir yayın da bulamadık.

Hız ölçümü bakımından literatürle bizim aramızda belirgin bir yöntem farkı var. Bulduğumuz PCB çalışmalarının neredeyse hepsi hızı **masaüstü GPU'sunda FPS** olarak veriyor. Uç cihaz ölçümleri birkaç tane: MicroDETR için Jetson TX2'de 18,9 FPS, CSPGhost-YOLO için Jetson Nano'da yaklaşık 25 FPS (†) ([Hu ve ark., 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13319737/); [CSPGhost-YOLO](https://www.sciencedirect.com/science/article/abs/pii/S0263224126002307)). ONNX Runtime ile CPU gecikmesi ölçen bir PCB sınıflandırma çalışması bulamadık. Bu yüzden bizim gecikme tablomuz bu literatürdeki GPU FPS sayılarıyla sayısal olarak karşılaştırılamaz.

En uygun dış referanslar, mimarilerin kendi makalelerindeki **mobil CPU** ölçümleri. Apple M3 de bir ARM işlemci olduğu için bu ölçümler bizim kurulumumuza en yakın olanlar.

**Tablo 4. Kullandığımız ağırlıklar, ImageNet değerleri ve DeepPCB sonuçlarımız**

| Model | Ön eğitimli ağırlık (timm 1.0.31 varsayılanı / torchvision) | Bu ağırlığın ImageNet top-1'i | Parametre (ImageNet başlığıyla) | MACs | Orijinal makale top-1 | Bizim test Acc (3 seed) | Ön gecikme (M3 CPU, ms) * |
|---|---|---|---|---|---|---|---|
| MobileNetV1 | `mobilenetv1_100.ra4_e3600_r224_in1k` | 75,39 | 4,23 M | 0,6 G | 70,6 | 98,84 ± 0,08 | ~4,3 |
| MobileNetV2 | `mobilenetv2_100.ra_in1k` | 72,91 | 3,50 M | 0,3 G | 72,0 | 98,68 ± 0,14 | ~3,0 |
| MobileNetV3-Large | `mobilenetv3_large_100.ra_in1k` | 75,78 | 5,48 M | 0,2 G | 75,2 | 98,54 ± 0,08 | ~3,5 |
| MobileNetV4-Conv-S | `mobilenetv4_conv_small.e2400_r224_in1k` | 73,76 | 3,77 M | 0,2 G | 73,8 | 98,91 ± 0,07 | ~2,1 |
| ShuffleNetV2 1× | torchvision `shufflenet_v2_x1_0` (IMAGENET1K_V1) | 69,36 | 2,28 M | 0,146 G (FLOPs) | 69,4 | 99,00 ± 0,08 | ~1,6 |
| EfficientFormer-L1 | `efficientformer_l1.snap_dist_in1k` | 80,50 | 12,29 M | 1,3 G | 79,2 (300 epoch) / 80,2 (1000 epoch, damıtılmış) | 99,07 ± 0,13 | ~11,6 |

\* **Ön ölçüm:** Apple M3, ONNX Runtime, 4 iş parçacığı, batch 1, **pilde** yapıldı. Kesin ölçüm demo bilgisayarında yapılacak. Parametre sayıları 1.000 sınıflı ImageNet başlığıyla verildi; 6 sınıflı başlıkla biraz daha düşük.

Tablo 4'ün kaynakları:

- ImageNet top-1, parametre ve MACs değerleri timm sonuç dosyasından, model kartlarından ve torchvision kaynak kodundan alındı ([timm results CSV](https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/results-imagenet.csv); [torchvision](https://github.com/pytorch/vision/blob/main/torchvision/models/shufflenetv2.py)).
- Orijinal makale değerleri şu yayınlardan: [Howard ve ark., 2017](https://ar5iv.labs.arxiv.org/html/1704.04861); [Sandler ve ark., 2018](https://ar5iv.labs.arxiv.org/html/1801.04381); [Howard ve ark., 2019](https://arxiv.org/abs/1905.02244); [Qin ve ark., 2024](https://arxiv.org/html/2404.10518v2); [Ma ve ark., 2018](https://ar5iv.labs.arxiv.org/html/1807.11164); [Li ve ark., 2022](https://ar5iv.labs.arxiv.org/html/2206.01191).
- timm ağırlıkları timm'in kendi eğitim tarifleriyle eğitildiği için orijinal makale değerlerinden genellikle yüksek. Örneğin MobileNetV1: 75,39'a karşı 70,6.

**ImageNet sıralaması DeepPCB sıralamasını öngörmüyor.** ImageNet'te en düşük olan ShuffleNetV2 (69,36), DeepPCB'de ilk iki arasında yer alıyor. ImageNet'te ikinci olan MobileNetV3-L ise (75,78) bizde son sırada. Bu, ikili ve yapay kusurlu görüntülerde doğruluğun tavana yakın olmasıyla ve farkların anlamsız çıkmasıyla tutarlı.

**Gecikme sıralamamız mimari makalelerinin kendi CPU ölçümleriyle büyük ölçüde örtüşüyor.** Üç makale de FLOPs'un hız için zayıf bir gösterge olduğunu savunuyor:

- **ShuffleNetV2** makalesi FLOPs'u hızın "dolaylı" bir göstergesi sayıyor ve hedef platformda doğrudan ölçmeyi öneriyor. Snapdragon 810'da, tek iş parçacığıyla, neredeyse aynı FLOPs'ta ShuffleNetV2 1× saniyede 24,4 görüntü işliyor; 0,75 MobileNetV2 ise 15,9 ([Ma ve ark., 2018](https://ar5iv.labs.arxiv.org/html/1807.11164)). Bizde de ShuffleNetV2 en hızlı model.
- **MobileNetV4** makalesinde Conv-S, Pixel 6 CPU'sunda 2,4 ms. Aynı sütunda MobileNetV2 5,0 ms, MobileNetV1 6,1 ms görünüyor. Sütun başlığını doğrudan okuyamadık; sütunu özetteki 2,4 ms değerinden eşleştirdik ([Qin ve ark., 2024](https://arxiv.org/html/2404.10518v2)). Bizim V4-S < V2 < V1 sıramız bu yönle aynı.
- **EfficientFormer-L1** iPhone 12'nin NPU'sunda 1,6 ms ile "MobileNet hızında". Ama aynı makalenin Tablo 1'ine göre iPhone 12 **CPU'sunda** 11,5 ms; MobileNetV2 (3,5 M) ise 8,0 ms ([Li ve ark., 2022](https://ar5iv.labs.arxiv.org/html/2206.01191)). Bizim ön ölçümümüzde EfficientFormer-L1'in en yavaş model çıkması bununla uyumlu. Raporda şu açıkça yazılmalı: EfficientFormer'ın hız avantajı hızlandırıcıya (NPU) özgü; CPU'da geçerli değil.

Tek ayrışma MobileNetV3-L'de. Kendi makalesi V3-L'nin Pixel telefonlarda V2'den hızlı olduğunu bildiriyor (51'e karşı 64 ms) ([Howard ve ark., 2019](https://arxiv.org/abs/1905.02244)). Bizim ön ölçümümüzde ise V3-L, V2'den yavaş (3,5'e karşı 3,0 ms). Olası bir açıklama: MobileNetV4 makalesi SE blokları ve bazı aktivasyonların her donanımda iyi desteklenmediğini yazıyor; V3'ün SE ve hard-swish katmanları ONNX Runtime CPU çekirdeklerinde V2'nin sade ReLU6 bloklarından daha az verimli çalışıyor olabilir ([Qin ve ark., 2024](https://arxiv.org/html/2404.10518v2)). Bu **ölçülmemiş bir hipotez**. Ölçümümüz de ön ölçüm olduğu için kesin ölçümden sonra yeniden değerlendirilmeli.

## Neyi karşılaştırabiliriz, neyi karşılaştıramayız

Literatür karşısında konumumuzu dürüstçe çizmek için iki yönü birlikte göstermek gerekiyor: kurulumumuzun daha sıkı olduğu noktalar ve daha kolay olduğu noktalar.

**Tablo 5. Kurulumumuzun literatüre göre konumu**

| Boyut | Bu çalışma | Literatürde gördüğümüz | Etki |
|---|---|---|---|
| Ayrım | Resmi `test.txt` korunuyor; trainval görüntü düzeyinde bölünüyor | Çoğunlukla rastgele 8:1:1 ya da belirtilmemiş; PKU sınıflandırmasında kesim düzeyinde rastgele | **Daha sıkı** |
| Tekrar ve varyans | 3 seed, ortalama ± standart sapma | Çoğunlukla tek koşu; YOLO-SAM 5 koşu veriyor; PCBVisionNet sapma vermiyor | **Daha sıkı** |
| Anlamlılık | Kesin McNemar + Holm (seed başına 15 çift) | İncelediğimiz karşılaştırmalarda yok | **Daha sıkı** |
| Eğitim koşulları | Altı model için aynı | Temel modeller makaleden makaleye çok farklı skor alıyor (ör. YOLOv8 için 92,6–99,05) | **Daha sıkı** |
| Hız | CPU, ONNX Runtime, batch 1 (şimdilik ön ölçüm) | Masaüstü GPU FPS'i, nadiren Jetson | Farklı; daha çok dağıtıma yakın, ama henüz kesin değil |
| Yerelleştirme | Yok; GT kutuları hazır veriliyor | Tespit modelleri kutuyu da kendisi bulmak zorunda | **Daha kolay** |
| Girdi | Yalnızca test kesimi (şablon kullanılmıyor) | Orijinal yöntem şablon + test çifti kullanıyor | Farklı |
| Veri seti | Tek veri seti (DeepPCB) | Birçok çalışma PKU ve HRIPCB ile genellemeyi de sınıyor | Daha dar |

Kaynaklar: [Zhong ve ark., 2026](https://www.mdpi.com/2073-8994/18/11/1836); [Albalooshi & Qader, 2026](https://www.mdpi.com/2079-3197/14/8/168).

Tablodaki "daha sıkı" maddelerin yöntem dayanakları şunlar:

- **Birden çok seed ve ortalama ± sapma:** Bouthillier ve ark., veri örnekleme, ağırlık başlatma ve hiperparametre seçiminden gelen varyansın kıyas sonuçlarını belirgin biçimde etkilediğini gösteriyor ([Bouthillier ve ark., 2021](https://arxiv.org/abs/2103.03098)). Picard, ortalamadan belirgin biçimde ayrılan bir seed bulmanın "surprisingly easy" olduğunu yazıyor (hakemsiz ön baskı) ([Picard, 2021](https://arxiv.org/abs/2109.08203)). Bizde de model sıralamasının seed'e göre değişmesi bu uyarıları doğruluyor: seed 42'de EfficientFormer-L1 birinci, seed 43'te ShuffleNetV2.
- **McNemar testi:** Dietterich, sınıflandırıcıları tek bir test kümesinde karşılaştırmak için McNemar testini öneriyor ([Dietterich, 1998](https://doi.org/10.1162/089976698300017197)).
- **Holm düzeltmesi:** Çoklu karşılaştırmada birinci tür hatayı kontrol ediyor ([Holm, 1979](https://www.jstor.org/stable/4615733)).
- **Tahmin olasılıklarının ~%91–93'te toplanması:** Bu bir belirsizlik işareti değil. Label smoothing 0,1, hedef olasılığı yaklaşık 0,9 + 0,1/6 ≈ 0,917'de sınırlıyor (kendi hesabımız). Label smoothing'in modelin aşırı güvenli olmasını engellediği bilinen bir etki ([Müller ve ark., 2019](https://arxiv.org/abs/1906.02629)).

Kurulumumuzun dört sınırlılığı da raporda açıkça yazılmalı:

1. **Görüntü düzeyi ayrım, kart tasarımı düzeyinde bir ayrım değil.** DeepPCB görüntüleri gruplar hâlinde (ör. `group44000`). Aynı gruptaki kart tasarımlarının hem trainval'de hem testte bulunup bulunmadığını kontrol etmedik.
2. **Veri seti tavana yakın.** DeepPCB'nin ikili ve hizalı görüntülerden, büyük ölçüde yapay kusurlardan oluşması bu sınıflandırma görevini görece kolaylaştırıyor. README ve Yan ve ark. kusurların çoğunun elle eklendiğini yazıyor ([DeepPCB README](https://raw.githubusercontent.com/tangsanli5201/DeepPCB/master/README.md); [Yan ve ark., 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13619565)). Lv ve ark. de DeepPCB'yi büyük ölçüde yapay sentezle üretilmiş veri setleri arasında sayıyor ([Lv ve ark., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11263390/)). Bu yüzden %99 doğruluk gerçek bir fabrika AOI hattına doğrudan taşınamaz.
3. **Gecikme değerleri henüz ön ölçüm.** Pilde ve başka uygulamalar açıkken alındı; kesin ölçüm demo bilgisayarında yapılacak.
4. **Literatür taraması sınırlı.** IEEE Xplore, Scopus ve Google Scholar doğrudan taranmadı; birçok sayı yalnızca özetten (†) alındı. İncelediğimiz dört derleme makalenin tam metinlerine de erişilemedi ([Ling & Isa, 2023](https://doi.org/10.1109/ACCESS.2023.3245093); [Chen ve ark., 2023](https://doi.org/10.1109/ACCESS.2023.3339561); [He ve ark., 2025](https://www.sciencedirect.com/science/article/pii/S259012302502506X); [Montoya Magaña ve ark., 2025](https://www.mdpi.com/2504-4990/8/1/5)).

**44000020 bulgusu incelediğimiz yayınlarda geçmiyor.** DeepPCB test görüntüsü `group44000/44000/44000020_test.jpg` üzerine yeşil kutular ve sınıf adları çizilmiş. Renk taramamıza göre bu durum 3.001 kaynak görüntüden yalnızca bunda var ve bu görüntüden 9 test kesimi çıkıyor.

İncelediğimiz kaynaklarda DeepPCB'nin etiketlerini ya da görüntülerini sistemli biçimde denetleyen bir çalışmaya rastlamadık. Çizili kutular da bu kaynaklarda bildirilmemiş. DeepPCB'nin GitHub issue sayfası taranmadığı için bulgu raporda "bildiğimiz kadarıyla daha önce bildirilmemiş" diye yazılmalı.

Bunun yanında bazı "short" etiketli kesimlerde altı modelin de yüksek güvenle "copper" demesi olası bir etiket hatasına işaret ediyor. Ancak bu, bir kaynakla doğrulanmış bir etiket hatası değil; olası bir bulgu olarak sunulmalı. DsPCBSD+ yazarlarının benzer görünen kusurlarda etiketi ekip tartışmasıyla belirlediğini yazması (†), PCB kusur sınıflarının birbirine karışabildiğini gösteren genel bir işaret ([Lv ve ark., 2024](https://www.nature.com/articles/s41597-024-03656-8)).

## Sonuç

Literatürle karşılaştırma bize iki şey söylüyor:

1. **DeepPCB'de doğruluk tavana yakın, mimarileri ayırmak için zayıf bir ölçüt.** Tespit çalışmalarında iyileşmeler koşular arası oynamadan küçük. Bizim sınıflandırıcılarımız arasındaki farklar da tutarlı biçimde anlamlı değil. Dolayısıyla bu veri setinde "hangi hafif mimari?" sorusunun cevabı doğruluktan değil, gecikme ve boyuttan çıkıyor. Ön ölçümümüzde ShuffleNetV2 ve MobileNetV4-Conv-S öne çıkıyor; EfficientFormer-L1'in "MobileNet hızı" ise CPU'da geçerli değil. Bu sonuçlar kesin ölçümden sonra doğrulanmalı.
2. **Çalışmamızın asıl katkısı daha yüksek bir sayı değil, daha temiz bir protokol.** Resmi görüntü düzeyi ayrımı, aynı eğitim koşulları, üç seed, anlamlılık testi ve CPU gecikmesinin aynı çalışmada birleştiğine incelediğimiz yayınlarda rastlamadık. Buna karşılık yerelleştirme yapmıyoruz. Bu yüzden sonuçlarımız bir tespit sisteminin yalnızca sınıflandırma bileşeni için bir referans noktası olarak okunmalı.

Raporda bu iki yön birlikte söylendiğinde iddia hem savunulabilir hem dürüst olur.

## Kaynakça

**DeepPCB ve tespit çalışmaları**

1. Tang, S., He, F., Huang, X., Yang, J. (2019). Online PCB Defect Detector On A New PCB Defect Dataset. arXiv ön baskısı, arXiv:1902.06197. DOI 10.48550/arXiv.1902.06197. https://arxiv.org/abs/1902.06197 ‡
2. DeepPCB veri seti deposu ve README. https://github.com/tangsanli5201/DeepPCB
3. Du, B., Wan, F., Lei, G., Xu, L., Xu, C., Xiong, Y. (2023). YOLO-MBBi: PCB Surface Defect Detection Method Based on Enhanced YOLOv5. *Electronics* 12(13), 2821. DOI 10.3390/electronics12132821
4. Kiobya, T., Zhou, J., Maiseli, B., Khan, M. (2024). Attentive context and semantic enhancement mechanism for printed circuit board defect detection with two-stage and multi-stage object detectors. *Scientific Reports* 14, 18124. DOI 10.1038/s41598-024-69207-8
5. Liu, J., Kang, B., Liu, C., Peng, X., Bai, Y. (2024). YOLO-BFRV: An Efficient Model for Detecting Printed Circuit Board Defects. *Sensors* 24(18), 6055. DOI 10.3390/s24186055
6. Lin ve ark. (2025). Optimized Design of YOLOv5s Algorithm for Printed Circuit Board Surface Defect Detection. *Engineering Reports* (Wiley). DOI 10.1002/eng2.13117 † (yalnızca özet; yazar listesi doğrulanmadı)
7. Song, Zhou, Ma, Qi, Wang, Hu (2025). YOLO-HDEW: An Efficient PCB Defect Detection Model. *Electronics* 14(17), 3383. DOI 10.3390/electronics14173383
8. Elsharkawy (2025). Enhanced YOLOv11 framework for high precision defect detection in printed circuit boards. *Scientific Reports* 15, 42550. DOI 10.1038/s41598-025-27415-w
9. Chen, Ke, Meng (2025). Small defect detection in printed circuit boards based on the multiscale edge strengthening and an improved YOLOv10. *Scientific Reports* 15, 36445. DOI 10.1038/s41598-025-20387-x
10. Zhong, Zhang, Wang (2026). YOLO-SAM: An Asymmetric Lightweight Detector with Space-to-Depth Convolution for PCB Defect Detection. *Symmetry* 18(11), 1836. DOI 10.3390/sym18111836
11. Edula, Badwe, Bagade (2026). RefDiffNet: Learning to Expose Subtle PCB Defects Before Detection. arXiv ön baskısı, arXiv:2606.00852. https://arxiv.org/html/2606.00852 ‡
12. Yuan, Tang, Ning, Yang (2024). LW-YOLO. *Symmetry* 16(4), 418. DOI 10.3390/sym16040418
13. A lightweight PCB defect detection method based on group convolution and adaptive pruning. *PeerJ Computer Science*, cs-3243. https://peerj.com/articles/cs-3243/ † (sayfa 403 hatası verdi; yazarlar doğrulanmadı)
14. Silva, L. H. d. S. ve ark. (2019). Automatic optical inspection for defective PCB detection using transfer learning. 2019 IEEE Latin American Conference on Computational Intelligence (LA-CCI), s. 1–6. (Okunmadı; Kiobya ve ark. 2024 üzerinden aktarıldı)

**PCB sınıflandırma çalışmaları**

15. Albalooshi, Qader (2026). PCBVisionNet. *Computation* 14(8), 168. DOI 10.3390/computation14080168 §
16. Sudeep-Samarth. PCB-Defect-Inspection (GitHub deposu). https://github.com/Sudeep-Samarth/PCB-Defect-Inspection ‡
17. Asuti, Benni, Ramesh B T, Kannari, Chaitra, Kavitha, Mishra (2026). TRIBRID-Optimized MobileNetV3. Research Square ön baskısı. DOI 10.21203/rs.3.rs-10433184/v1 ‡
18. Huang, W., Wei, P. (2019). A PCB Dataset for Defects Detection and Classification. arXiv:1901.08204. https://arxiv.org/abs/1901.08204
19. Deep Learning Based Automated Defect Classification in PCB Manufacturing Using CNNs. ResearchGate, yayın no. 398473411. † (yalnızca özet)
20. Convolutional neural network-based multi-label classification of PCB defects (2018). *The Journal of Engineering* (IET). DOI 10.1049/joe.2018.8279 † (yalnızca özet)
21. Bhattacharya, A., Cloutier, S. G. (2022). End-to-end deep learning framework for printed circuit board manufacturing defect classification. *Scientific Reports* 12, 12559. DOI 10.1038/s41598-022-16302-3 (başlığına rağmen bir tespit çalışması; PKU verisi)

**Hafif omurgalı PCB dedektörleri**

22. Liao, Lv, Li, Luo, Zhu, Jiang (2021). YOLOv4-MN3. *Applied Sciences* 11(24), 11701. DOI 10.3390/app112411701
23. Wang, Y., Chen, Z., Wang, J., Shang, P., Sowmya, A., Sun, C. (2025). PCB Defect Detection Based on Lightweight Deep Learning Fusion Model. *Sensors* 25(24), 7403. DOI 10.3390/s25247403
24. Yu, S. ve ark. (2025). A lightweight detection algorithm of PCB surface defects based on YOLO. *PLOS ONE* 20(4), e0320344. DOI 10.1371/journal.pone.0320344
25. Hu, Y., Zou, X., Huang, X., Tian, S. (2026). MicroDETR. *Scientific Reports* 16. DOI 10.1038/s41598-025-28617-y
26. CSPGhost-YOLO (2026). *Measurement* (Elsevier). https://www.sciencedirect.com/science/article/abs/pii/S0263224126002307 † (yalnızca özet)

**Mimariler ve ön eğitimli ağırlıklar**

27. Howard, A. G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., Andreetto, M., Adam, H. (2017). MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications. arXiv:1704.04861
28. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR 2018, s. 4510–4520. arXiv:1801.04381
29. Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q. V., Adam, H. (2019). Searching for MobileNetV3. ICCV 2019. arXiv:1905.02244
30. Ma, N., Zhang, X., Zheng, H.-T., Sun, J. (2018). ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design. ECCV 2018 (yayın yeri arXiv kaydında yazmıyor; bildiri kitabından doğrulanmalı). arXiv:1807.11164
31. Qin, D., Leichner, C., Delakis, M., Fornoni, M., Luo, S., Yang, F., Wang, W., Banbury, C., Ye, C., Akin, B., Aggarwal, V., Zhu, T., Moro, D., Howard, A. (2024). MobileNetV4 – Universal Models for the Mobile Ecosystem. ECCV 2024 (doğrulanmalı). arXiv:2404.10518
32. Li, Y., Yuan, G., Wen, Y., Hu, J., Evangelidis, G., Tulyakov, S., Wang, Y., Ren, J. (2022). EfficientFormer: Vision Transformers at MobileNet Speed. NeurIPS 2022 (doğrulanmalı). arXiv:2206.01191
33. Wightman, R., Touvron, H., Jégou, H. (2021). ResNet strikes back: An improved training procedure in timm. arXiv:2110.00476 (timm'in "ra" ağırlık tarifleri)
34. timm (pytorch-image-models) ImageNet sonuç dosyası ve model kartları. https://github.com/huggingface/pytorch-image-models ; torchvision ShuffleNetV2 kaynak kodu. https://github.com/pytorch/vision

**Yöntem, sızıntı ve değerlendirme**

35. McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika* 12(2), 153–157. DOI 10.1007/BF02295996
36. Dietterich, T. G. (1998). Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms. *Neural Computation* 10(7), 1895–1923. DOI 10.1162/089976698300017197
37. Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics* 6(2), 65–70. JSTOR 4615733
38. Bouthillier, X., Delaunay, P., Bronzi, M., Trofimov, A., Nichyporuk, B., Szeto, J., Sepah, N., Raff, E., ve diğerleri (2021). Accounting for Variance in Machine Learning Benchmarks. MLSys 2021. arXiv:2103.03098
39. Picard, D. (2021). Torch.manual_seed(3407) is all you need. arXiv:2109.08203 ‡
40. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV 2017, s. 618–626. DOI 10.1109/ICCV.2017.74
41. Müller, R., Kornblith, S., Hinton, G. (2019). When Does Label Smoothing Help? NeurIPS 2019. arXiv:1906.02629
42. Bussola, N., Marcolini, A., Maggio, V., Jurman, G., Furlanello, C. (2021). AI Slipping on Tiles: Data Leakage in Digital Pathology. ICPR 2021 Workshops, LNCS, s. 167–182. DOI 10.1007/978-3-030-68763-2_13
43. Kapoor, S., Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4, 100804. DOI 10.1016/j.patter.2023.100804
44. Bolya, D., Foley, S., Hays, J., Hoffman, J. (2020). TIDE: A General Toolbox for Identifying Object Detection Errors. ECCV 2020, LNCS 12348. DOI 10.1007/978-3-030-58580-8_33

**Derlemeler ve veri setleri**

45. Ling, Q., Isa, N. A. M. (2023). Printed Circuit Board Defect Detection Methods Based on Image Processing, Machine Learning and Deep Learning: A Survey. *IEEE Access* 11, 15921–15944. DOI 10.1109/ACCESS.2023.3245093
46. Chen, X., Wu, Y., He, X., Ming, W. (2023). A Comprehensive Review of Deep Learning-Based PCB Defect Detection. *IEEE Access* 11, 139017–139038. DOI 10.1109/ACCESS.2023.3339561
47. He, Z., Lian, Y., Wang, Y., Lu, Z. (2025). A comprehensive review of research on surface defect detection of PCBs based on machine vision. *Results in Engineering* 27, 106437. DOI 10.1016/j.rineng.2025.106437 † (tam metin okunamadı)
48. Montoya Magaña, B., Hernández-Uribe, Ó., Cárdenas-Robledo, L., Cantoral-Ceballos, J. (2025). Deep Learning Algorithms for Defect Detection on Electronic Assemblies: A Systematic Literature Review. *Machine Learning and Knowledge Extraction* 8(1), 5. DOI 10.3390/make8010005 †
49. Lv, S., Ouyang, B., Deng, Z., Liang, T., Jiang, S., Zhang, K. (2024). A dataset for deep learning based detection of printed circuit board surface defect (DsPCBSD+). *Scientific Data* 11, 811. DOI 10.1038/s41597-024-03656-8
50. Yan ve ark. (2026). Industrial Printed Circuit Board Surface Defect Dataset for Object Detection. *Scientific Data* 13, 1356. DOI 10.1038/s41597-026-07684-4
