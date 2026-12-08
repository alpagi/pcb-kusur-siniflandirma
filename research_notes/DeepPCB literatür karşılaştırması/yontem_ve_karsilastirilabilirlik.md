# Yöntem ve karşılaştırılabilirlik: DeepPCB'de kesim sınıflandırması ile tespit çalışmalarının karşılaştırılması

Not: Kaynakların hepsi bu oturumda arandı. "Doğrulandı" ibaresi, künyenin Crossref, arXiv API veya yayıncı sayfasından kontrol edildiği anlamına gelir. Yalnızca arama özetinden (snippet) gelen bilgiler ayrıca işaretlendi.

## 1. Kesim/yama düzeyinde rastgele ayrımın sızıntı yaratması (veri sızıntısı)

### Takeaway
Aynı kaynaktan (hasta, slayt, kart) gelen parçalar hem eğitimde hem testte olursa doğruluk şişer. Dijital patolojide bu şişme %41'e kadar ölçülmüş. Kapoor ve Narayanan da bunu ("eğitim ve test örneklerinin bağımsız olmaması") 17 alanda yüzlerce makaleyi etkileyen bir sızıntı türü olarak sınıflandırıyor. PCB'ye özgü bir sızıntı analizi bulunamadı. Projenin orijinal görüntü düzeyindeki ayrımı (kart başına) korumasını bu genel literatür destekliyor.

### Cited Findings
- Bussola, Marcolini, Maggio, Jurman, Furlanello, "AI Slipping on Tiles: Data Leakage in Digital Pathology". ICPR 2021 Workshops (Pattern Recognition. ICPR International Workshops and Challenges), LNCS, s. 167–182, 2021, DOI 10.1007/978-3-030-68763-2_13. arXiv ön baskısı 1909.06539 (doğrulandı). Bulgu: aynı denekten gelen karolar (tile) hem eğitimde hem doğrulamada olunca, düzgün tasarlanmış 10×5 tekrarlı çapraz doğrulamada bile tahmin skorları %41'e kadar şişebiliyor. Sızıntı tipik olarak "deneklerin bölümlemede hesaba katılmadığı" deneylerde ortaya çıkıyor ve slaytların alt bölgeleri (karolar) kullanıldığında ağırlaşıyor — [arXiv 1909.06539](https://arxiv.org/abs/1909.06539); [Springer](https://link.springer.com/chapter/10.1007/978-3-030-68763-2_13)
  - Veri: TCGA ve GTEx dahil 3 histoloji veri seti, 4 görev, ~374 denek, ~27.000+ karo (sürümler arasında denek ve slayt sayısı biraz farklı; ön baskıda 373 denek ve 543 slayt). Kaynak: arama özeti — [Springer](https://link.springer.com/chapter/10.1007/978-3-030-68763-2_13)
- Kapoor & Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science". *Patterns* 4, 100804 (2023), DOI 10.1016/j.patter.2023.100804 (doğrulandı). Sızıntı taksonomisinde **L3.2 "Nonindependence between training and test samples"** var. Örnek olarak, aynı hastanın farklı gözlemlerinin hem eğitim hem testte kullanıldığı bir histopatoloji çalışması veriliyor. İddia "yeni hastalar" hakkında olduğu için bu değerlendirme iddiaya uymuyor. Çalışma 17 alanda 22 makale buluyor; bunlar toplam 294 makaleyi etkileyen sızıntıyı belgeliyor — [PMC10499856](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)
- Uzaktan algılama / ekoloji örneği: Ploton ve ark., "Spatial validation reveals poor predictive performance of large-scale ecological mapping models". *Nature Communications* 11 (2020), DOI 10.1038/s41467-020-18321-y. Künye Crossref ile doğrulandı. **İçerik bu oturumda okunmadı:** uzamsal özilişki nedeniyle rastgele çapraz doğrulamanın başarıyı olduğundan yüksek gösterdiği bilinen ana mesajdır, ancak sayılar raporda kullanılmadan önce makaleden kontrol edilmeli — [DOI](https://doi.org/10.1038/s41467-020-18321-y)
- 2026 tarihli meme histopatolojisi (BreaKHis) çalışmalarında görüntü düzeyinden hasta düzeyine geçince doğruluk düşüyor: 8 sınıfta %58,6, ikili sınıflamada %92,1. Bir benchmark makalesi ise "literatürdeki performans farklarının büyük olasılıkla görüntü düzeyi bölme gibi sızıntılardan kaynaklandığını" yazıyor. **Yalnızca arama özetinden alındı, tam metin okunmadı** — [PMC13194997](https://pmc.ncbi.nlm.nih.gov/articles/PMC13194997/); [Frontiers Digital Health 2026](https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2026.1752938/full)
- DeepPCB README'sine göre resmi ayrım görüntü düzeyindedir: "We separate 1,000 images as training set and the remains as test set." — [DeepPCB GitHub](https://github.com/tangsanli5201/DeepPCB)

### Inferences
- DeepPCB'de tek bir 640×640 görüntüden birden çok kusur kesimi çıkıyor ve aynı görüntü grubundaki kartlar benzer desen taşıyor. Kesimler rastgele bölünseydi aynı kartın deseni (iz/pad geometrisi, arka plan) hem eğitimde hem testte görünürdü. Patolojideki "aynı denekten karo" durumunun karşılığı budur ve doğruluğun şişmesi beklenir. Projenin `test.txt` ayrımını koruması (gereksinim 5) Kapoor & Narayanan'ın L3.2 maddesine karşı alınmış bir önlem olarak sunulabilir.
- Kesim sınıflandırması yapan DeepPCB çalışmalarıyla (bkz. Bölüm 2/5) karşılaştırma yapılırken o çalışmanın kesim düzeyinde mi, görüntü düzeyinde mi böldüğü raporda sorgulanmalı. Bölme yöntemi belirtilmemişse karşılaştırma zayıftır.
- Not: DeepPCB resmi test kümesi de bir "grup" (ör. 44000) içindeki diğer görüntülerle aynı kart tasarımını paylaşabilir. Yani görüntü düzeyi ayrım, kart *tasarımı* düzeyinde bir ayrım değildir. Bu, raporda bir sınırlılık olarak belirtilebilir (çıkarım; doğrulanmadı).

### Gaps
- PCB'ye özgü, kesim düzeyi ile görüntü düzeyi ayrımın etkisini ölçen bir makale bulunamadı.
- Ploton ve ark. 2020'nin sayısal bulguları bu oturumda okunmadı.

## 2. DeepPCB doygun/kolay mı? İkili görüntüler, şablon, etiket hataları

### Takeaway
DeepPCB görüntüleri bilerek eşiklenmiş (ikili), şablonla hizalı, 640×640 boyutlu ve çoğunlukla yapay olarak eklenmiş kusurlar içeriyor. Tespit sonuçları mAP olarak ~%97–99 bandında yığılıyor. Bu, veri setinin "doygunluğa yakın" olduğunu destekliyor. Ancak resmi değerlendirme IoU > 0,33 kullanıyor, bu yüzden mAP sayıları kendi aralarında bile her zaman karşılaştırılabilir değil. DeepPCB'de çizilmiş kutular gibi etiket ya da görüntü hatası bildiren yayınlanmış bir kaynak bulunamadı. Projenin 44000020 bulgusu bilgimiz dahilinde literatürde belgelenmemiş.

### Cited Findings
- **Orijinal makale:** Tang, He, Huang, Yang, "Online PCB Defect Detector On A New PCB Defect Dataset", arXiv:1902.06197 (2019), doğrulandı. Girdi "kusursuz şablon + kusurlu test görüntüsü" çiftidir. Veri seti 1.500 görüntü çifti ve 6 kusur türünden oluşur. Sonuç: "98.6% mAP @ 62 FPS" — [arXiv](https://arxiv.org/abs/1902.06197)
- **README (veri edinimi):** "All the images in this dataset are obtained from a linear scan CCD in resolution around 48 pixels per 1 millimetre." İkileştirme: "a threshold is carefully selected to employ binarization to avoid illumination disturbance." Görüntüler 640×640 alt görüntülere kesilmiş ve "aligned through template matching techniques". Şablonlar "manually checked and cleaned" — [DeepPCB GitHub](https://github.com/tangsanli5201/DeepPCB)
- **Resmi metrik:** "The average precision rate and F-score are used for evaluation." Bir tespitin doğru sayılması için aynı sınıftan bir yer-gerçeği kutusuyla IoU'nun "larger than 0.33" olması gerekir. Veri yalnızca "research purpose" için kullanılabilir — [DeepPCB GitHub](https://github.com/tangsanli5201/DeepPCB)
- Bir UC Davis tezi (HALO-8) da %98,6'nın IoU=0,33'te olduğunu, IoU=0,5'te olmadığını vurguluyor. Tezde son DeepPCB çalışmalarının mAP@0.5'i "high nineties" düzeyine çıkardığı, FP32 temel modelin 0,968 mAP@0.5 aldığı ve küçük eğitim kümesinde QAT'in 0,860'a düştüğü yazıyor. **Yalnızca arama özetinden alındı** — [eScholarship HALO-8](https://escholarship.org/content/qt9qt3g183/qt9qt3g183.pdf)
- YOLOv11 tabanlı bir çalışma DeepPCB'de mAP@0.5 = %98,9 ve mAP@0.5:0.95 = %81 bildiriyor (**arama özeti**) — [PMC12663553](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12663553/)
- He, Lian, Wang, Lu, "A comprehensive review of research on surface defect detection of PCBs based on machine vision", *Results in Engineering* 27, 106437 (2025), DOI 10.1016/j.rineng.2025.106437. Künye Crossref ile doğrulandı. **Arama özetine göre:** son YOLO/Faster R-CNN türevleri DeepPCB'de mAP@0.5 ≈ %92–99, HRIPCB'de ≈ %95–99 alıyor ve modellerin çoğu gerçek endüstriyel ortamda kullanılmamış. Tam metin 403 hatası verdi, okunamadı — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S259012302502506X)
- **Yapay kusurlar:** Yan ve ark., "Industrial Printed Circuit Board Surface Defect Dataset for Object Detection", *Scientific Data* 13, 1356 (2026), DOI 10.1038/s41597-026-07684-4. Bu çalışmaya göre DeepPCB'de "most defects in the tested images are manually introduced artificial defects"; yani kusurlar üretim hattında doğal oluşmuş anomaliler değil. HRIPCB ise "1,386 synthesized PCB defect images with 6 defect categories" içeriyor ve "closer to a controlled reference-based benchmark than to the AOI imaging conditions" — [PMC13619565](https://pmc.ncbi.nlm.nih.gov/articles/PMC13619565)
- Etiket hatası araştırması: "DeepPCB annotation errors / label noise" aramaları DeepPCB'ye özgü bir rapor döndürmedi. DsPCBSD+ makalesi (Lv ve ark. 2024) benzer görünen ya da üst üste binen kusurlarda etiketi grup tartışmasıyla belirlediklerini yazıyor (**arama özeti**). Bu bilgi PCB etiketlemesinin genel zorluğuna kanıttır, DeepPCB'deki hatalara değil — [Scientific Data 2024](https://www.nature.com/articles/s41597-024-03656-8)

### Inferences
- İkili, hizalı görüntüler ve yapay kusurlar, kırpılmış kusurun sınıfını bulmayı görece kolaylaştırır. Projede altı modelin %98,5–99,1 arasında toplanması ve farkların anlamlı çıkmaması "tavan etkisi" ile tutarlıdır.
- Proje, DeepPCB test görüntüsü 44000020'nin üzerine kutu ve sınıf adı çizildiğini buldu. Bunu belgeleyen yayın bulunamadı. Raporda "bildiğimiz kadarıyla daha önce bildirilmemiş" diye ihtiyatlı yazılmalı. DeepPCB GitHub issue'ları bu oturumda taranmadı (bkz. Gaps).
- Projedeki "short olarak etiketli ama altı model de copper diyor" örnekleri, DsPCBSD+ yazarlarının değindiği kategori belirsizliğiyle uyumludur. Ancak DeepPCB etiketlerinin hatalı olduğu bir kaynakla kanıtlanmış değildir.

### Gaps
- DeepPCB GitHub issue sayfası ("drawn boxes", "label error") taranmadı. Çizilmiş kutu bulgusunun daha önce bildirilip bildirilmediği kesin değil.
- DeepPCB için "doygun" (saturated) kelimesini açıkça kullanan hakemli bir kaynak bulunamadı. Doygunluk, bildirilen mAP değerlerinden çıkarılan bir yorumdur.
- He ve ark. 2025 incelemesinin tablo ve rakamları doğrudan okunamadı (403).

## 3. PCB kusur tespiti incelemeleri (2020–2026): veri setleri, metrikler, karşılaştırılabilirlik

### Takeaway
Künyesi doğrulanmış dört inceleme/derleme bulundu. Ortak noktaları şunlar: DeepPCB ve PKU-Market-PCB/HRIPCB en çok kullanılan açık veri setleri; DsPCBSD+ gerçek fabrika AOI verisi olarak öne çıkıyor; metrikler mAP (IoU 0,5 veya 0,5:0,95), FPS, parametre sayısı ve recall. Çalışmalar farklı veri seti, IoU eşiği ve özel (custom) veri setleri kullandığı için makaleler arası doğrudan karşılaştırma zayıf.

### Cited Findings
- Ling, Q. & Isa, N. A. M., "Printed Circuit Board Defect Detection Methods Based on Image Processing, Machine Learning and Deep Learning: A Survey". *IEEE Access* 11, 15921–15944 (2023), DOI 10.1109/ACCESS.2023.3245093 (Crossref ile doğrulandı) — [DOI](https://doi.org/10.1109/ACCESS.2023.3245093)
- Chen, X., Wu, Y., He, X., Ming, W., "A Comprehensive Review of Deep Learning-Based PCB Defect Detection". *IEEE Access* 11, 139017–139038 (2023), DOI 10.1109/ACCESS.2023.3339561 (Crossref ile doğrulandı). Arama özetine göre CNN ve Transformer tabanlı mimarileri, yaygın değerlendirme metriklerini ve açık veri setlerini ele alıyor — [DOI](https://doi.org/10.1109/ACCESS.2023.3339561); [ResearchGate](https://www.researchgate.net/publication/376257937_A_Comprehensive_Review_of_Deep_Learning-based_PCB_Defect_Detection)
- He, Z., Lian, Y., Wang, Y., Lu, Z., "A comprehensive review of research on surface defect detection of PCBs based on machine vision". *Results in Engineering* 27, 106437 (2025), DOI 10.1016/j.rineng.2025.106437 (Crossref ile doğrulandı). Arama özetine göre 9 açık PCB yüzey veri setini, 14 yaygın kusur türünü ve değerlendirme metriklerini (mAP, FPS, parametre sayısı, recall) tanıtıyor — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S259012302502506X)
- Montoya Magaña, B., Hernández-Uribe, Ó., Cárdenas-Robledo, L., Cantoral-Ceballos, J., "Deep Learning Algorithms for Defect Detection on Electronic Assemblies: A Systematic Literature Review". *Machine Learning and Knowledge Extraction* 8(1), 5 (2025/2026), DOI 10.3390/make8010005 (Crossref ile doğrulandı; yayın tarihi 27.12.2025). Arama özetine göre incelenen çalışmaların %78,6'sı altı ya da daha az kusur türü tespit edebilen modeller kullanıyor ve PCB/PCBA çalışmalarında özel (custom) veri setleri baskın — [MDPI](https://www.mdpi.com/2504-4990/8/1/5)
- Veri seti künyeleri:
  - DsPCBSD+: Lv, S., Ouyang, B., Deng, Z., Liang, T., Jiang, S., Zhang, K., "A dataset for deep learning based detection of printed circuit board surface defect", *Scientific Data* 11 (2024), DOI 10.1038/s41597-024-03656-8 (doğrulandı). 10.259 görüntü ve 9 kategori içeriyor — [Scientific Data](https://www.nature.com/articles/s41597-024-03656-8); [PMC13619565](https://pmc.ncbi.nlm.nih.gov/articles/PMC13619565)
  - HRIPCB: Huang & Wei, ACAIT 2019 — [PDF](https://robotics.pkusz.edu.cn/static/papers/ACAIT2019-huangweibo1.pdf). Sayısı kaynağa göre değişiyor: 1.386 görüntü (Yan ve ark. 2026); bazı çalışmalar 693 görüntülük alt kümeyi kullanıyor (**arama özeti**, [PMC13280455](https://pmc.ncbi.nlm.nih.gov/articles/PMC13280455/))
- Yan ve ark. (2026) kendi kıyas deneyleri için "do not aim to claim the superiority of any specific model architecture" diyor ve sonuçların "mainly reflect detector performance under this specific industrial AOI imaging domain" olduğunu yazıyor. Yani sonuçların alana bağlı olduğunu kendileri kabul ediyor — [PMC13619565](https://pmc.ncbi.nlm.nih.gov/articles/PMC13619565)

### Inferences
- Raporun literatür bölümü bu dört incelemeye dayanarak "DeepPCB çalışmalarının büyük çoğunluğu tespit yapıyor ve mAP raporluyor" diyebilir. Ayrıca makalelerin farklı IoU eşikleri (DeepPCB resmi 0,33; YOLO çalışmaları 0,5 ve 0,5:0,95), farklı bölmeler ve farklı donanımlarda FPS raporladığı yazılabilir.
- Projenin "aynı koşullar, 3 seed, istatistik testi" tasarımı, incelemelerin işaret ettiği karşılaştırılabilirlik sorununa karşı bir katkı olarak sunulabilir.

### Gaps
- Dört incelemenin hiçbirinin tam metni okunamadı (IEEE/ScienceDirect erişimi). Karşılaştırılabilirlik hakkındaki doğrudan alıntılar bu yüzden eksik. İnceleme metinlerinden "IoU eşiği farklılığı" ya da "bölme protokolü" konusunda doğrudan cümle aktarılamadı.

## 4. Yöntem kaynakları (künyeleri doğrulandı)

### Takeaway
İstenen yöntem kaynaklarının hepsinin künyesi Crossref, arXiv API ya da yayıncı sayfasından doğrulandı. McNemar'ın özgün 1947 makalesi de eklendi.

### Cited Findings
- **McNemar (özgün test):** McNemar, Q., "Note on the sampling error of the difference between correlated proportions or percentages". *Psychometrika* 12(2), 153–157 (1947), DOI 10.1007/BF02295996 (Crossref) — [DOI](https://doi.org/10.1007/BF02295996)
- **Dietterich 1998:** Dietterich, T. G., "Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms". *Neural Computation* 10(7), 1895–1923 (1998), DOI 10.1162/089976698300017197 (Crossref). Sınıflandırıcıların tek bir test kümesinde karşılaştırılmasında McNemar testini önerir — [DOI](https://doi.org/10.1162/089976698300017197)
- **Holm 1979:** Holm, S., "A Simple Sequentially Rejective Multiple Test Procedure". *Scandinavian Journal of Statistics* 6(2), 65–70 (1979), JSTOR 4615733. DOI yok. Künye ikincil kaynaklardan doğrulandı; JSTOR sayfası otomatik erişimi engelledi. Yöntem, her doğru hipotez kombinasyonu için birinci tür hata düzeyini korur ve klasik Bonferroni'den daha güçlüdür — [JSTOR](https://www.jstor.org/stable/4615733); [Wikipedia: Holm–Bonferroni](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method)
- **Bouthillier ve ark. 2021:** Bouthillier, X., Delaunay, P., Bronzi, M., Trofimov, A., Nichyporuk, B., Szeto, J., Sepah, N., Raff, E., ve diğerleri, "Accounting for Variance in Machine Learning Benchmarks". *Proceedings of Machine Learning and Systems* 3 (MLSys 2021), arXiv:2103.03098. Resmi listede 16 yazar var; arXiv kaydı ilk 8'ini veriyor. Bulgular: veri örneklemesi, parametre başlatma ve hiperparametre seçiminden gelen varyans sonuçları belirgin biçimde etkiliyor; makale performans karşılaştırmaları için öneriler sunuyor — [MLSys proceedings](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html); [arXiv](https://arxiv.org/abs/2103.03098)
- **Picard 2021:** Picard, D., "Torch.manual_seed(3407) is all you need: On the influence of random seeds in deep learning architectures for computer vision". arXiv:2109.08203 (2021), hakemli dergide yayımlanmamış ön baskı. CIFAR-10'da 10⁴'e kadar seed taranmış. Sonuç: varyans çok büyük olmasa da ortalamadan belirgin biçimde iyi ya da kötü bir aykırı seed bulmak "surprisingly easy" — [arXiv](https://arxiv.org/abs/2109.08203)
- **Grad-CAM:** Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., Batra, D., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization". ICCV 2017, s. 618–626, DOI 10.1109/ICCV.2017.74. Genişletilmiş sürüm: *IJCV* 128, 336–359 (2020; çevrimiçi 2019), DOI 10.1007/s11263-019-01228-7. arXiv:1610.02391. Yöntem, son evrişim katmanına akan gradyanlarla kaba bir yerelleştirme haritası üretir — [DOI ICCV](https://doi.org/10.1109/ICCV.2017.74); [arXiv](https://arxiv.org/abs/1610.02391)
- **Label smoothing:** Müller, R., Kornblith, S., Hinton, G., "When Does Label Smoothing Help?". NeurIPS 2019, arXiv:1906.02629. Bulgular: label smoothing ağın aşırı güvenli olmasını engelliyor ve model kalibrasyonunu iyileştiriyor. Ancak label smoothing ile eğitilen bir öğretmen modelden bilgi damıtma daha az etkili oluyor. Makale, sondan bir önceki katmanın temsillerinin sınıf kümeleri hâlinde sıkılaştığını görselleştiriyor — [arXiv](https://arxiv.org/abs/1906.02629)

### Inferences
- Projedeki tahmin olasılıklarının ~%91–93'te toplanması, label smoothing 0,1'in hedef olasılığı en fazla 0,9 + 0,1/6 ≈ 0,917'ye sınırlamasıyla uyumludur (hesap çıkarımdır). Müller ve ark.'na atıfla bunun bir "belirsizlik" değil, eğitim hedefinin doğal sonucu olduğu yazılabilir.
- 3 seed ortalaması ± sapma vermek ve tek seed'e dayalı sıralamadan kaçınmak, Bouthillier ve ark. ile Picard'ın uyarılarıyla doğrudan gerekçelendirilebilir. Projede sıralamanın seed'e göre değişmesi bu literatürün öngördüğü durumdur.
- Kesin (exact) binom McNemar + Holm kullanımı Dietterich (1998) ve Holm (1979) ile gerekçelendirilir. Dietterich makalesi McNemar'ı tek eğitim/test bölmesi senaryosunda düşük birinci tür hata ile önerir. Ayrıntılar bu oturumda tam metinden okunmadı; özetle sınırlı kalınmalı.

### Gaps
- Dietterich 1998'in tam metni okunmadı. "McNemar'ın düşük birinci tür hata oranı" ifadesi bilinen içeriktir ama bu oturumda alıntıyla doğrulanmadı.
- Bouthillier ve ark.'nın tam yazar listesi (16 kişi) ve sayfa numaraları alınmadı.

## 5. Tespit mAP'i ile sınıflandırma doğruluğu arasındaki ilişki

### Takeaway
Tespit mAP'i yerelleştirme hatasını, sınıflandırma hatasını, yinelenen tespitleri, arka planı kusur sanmayı ve kaçırılan nesneleri tek sayıda birleştirir. Yer-gerçeği kutularından kesilmiş kusurları sınıflandırmak bunlardan yalnızca "sınıflandırma" bileşenini ölçer. Bu ayrımı resmî olarak yapan araçlar TIDE (Bolya ve ark. 2020) ve Hoiem ve ark. (2012). PCB verisinde yerelleştirme ile sınıflandırma hatasını ayrı ayrı raporlayan bir makale bulunamadı.

### Cited Findings
- Bolya, D., Foley, S., Hays, J., Hoffman, J., "TIDE: A General Toolbox for Identifying Object Detection Errors". ECCV 2020, LNCS 12348, DOI 10.1007/978-3-030-58580-8_33, arXiv:2008.08115 (doğrulandı). Altı hata türü tanımlar: (1) Classification: IoU_max ≥ t_f ama yanlış sınıf, yani doğru yerelleştirilmiş fakat yanlış etiketlenmiş; (2) Localization: doğru sınıf, t_b ≤ IoU ≤ t_f; (3) Both Cls+Loc; (4) Duplicate; (5) Background; (6) Missed GT. Varsayılanlar t_f = 0,5, t_b = 0,1. Makaleye göre "disentangling errors in object detection and instance segmentation from mAP is difficult" ve bir yanlış pozitif "a duplicate detection, misclassification, mislocalization, confusion with background, or even both" olabilir — [ar5iv](https://ar5iv.labs.arxiv.org/html/2008.08115); [DOI](https://doi.org/10.1007/978-3-030-58580-8_33)
- Hoiem, D., Chodpathumwan, Y., Dai, Q., "Diagnosing error in object detectors". ECCV 2012 (künye TIDE'ın kaynakçasından alındı; DOI bu oturumda doğrulanmadı). TIDE'a göre Hoiem yalnızca yanlış pozitifleri ele alıyor ve hem yanlış yerelleştirilmiş hem yanlış sınıflanmış nesneyi sınıflandırma hatası sayıyor — [ar5iv TIDE](https://ar5iv.labs.arxiv.org/html/2008.08115)
- DeepPCB'nin resmi değerlendirmesi IoU > 0,33 ve aynı sınıf eşleşmesi koşuluyla ortalama hassasiyet (AP) ve F-score kullanıyor. Yani tespit sonucu hem kutu hem sınıf doğruluğuna bağlı — [DeepPCB GitHub](https://github.com/tangsanli5201/DeepPCB)
- DeepPCB üzerinde kesilmiş kusur sınıflandırması bildiren çalışmalar (karşılaştırma için; **hepsi arama özeti, protokolleri okunmadı**):
  - PCBVisionNet (MDPI *Computation* 14(8), 168, DOI 10.3390/computation14080168): DeepPCB'de accuracy %98,27, F1 %98,39 — [MDPI](https://doi.org/10.3390/computation14080168)
  - "Deep Learning Based Automated Defect Classification in PCB Manufacturing Using CNNs" (ResearchGate): kusur bölgesi kesimleri + kusursuz yamalar, 6 kusur + kusursuz sınıf, %98,7 accuracy; sınıf listesinde pinhole yerine "missing hole" var — [ResearchGate](https://www.researchgate.net/publication/398473411_Deep_Learning_Based_Automated_Defect_Classification_in_PCB_Manufacturing_Using_CNNs)
  - Hakemsiz GitHub projesi: DeepPCB kesimlerinde MobileNetV2 %98,83 — [GitHub](https://github.com/Sudeep-Samarth/PCB-Defect-Inspection)
  - Daha eski bir yama sınıflandırma çalışması: 6 kategoride %89,89; en zor sınıf spur — [Semantic Scholar PDF](https://pdfs.semanticscholar.org/3a17/77dc8b92f8bf2fc14264f1d11b518e7c3555.pdf)

### Inferences
- Proje "oracle localization" (yer-gerçeği kutuları verilmiş) koşulunda çalışıyor. Bu, TIDE dilinde yalnızca "Classification" hata türünü ölçmeye karşılık gelir. Yerelleştirme, arka plan, yinelenen tespit ve kaçırma hataları tanım gereği sıfırdır. Bu yüzden %99 accuracy, %98,6 mAP'ten "daha iyi" diye okunamaz. İki sayı farklı sorulara cevap verir: sınıflandırma doğruluğu, tespit mAP'inin üst sınırlarından birini (yerelleştirme kusursuzken) yaklaşık olarak gösterir.
- Ek farklar: (a) mAP sıralamaya ve güven eşiğine dayalı bir alan ölçüsüdür, accuracy ise tek karar noktasında ölçülür; (b) DeepPCB'nin resmi IoU eşiği 0,33, YOLO çalışmalarında 0,5 veya 0,5:0,95; (c) tespit modelleri şablon görüntüyü de kullanabilir (orijinal DeepPCB yöntemi şablon + test çifti alır), projedeki sınıflandırıcı yalnızca test kesimini görür.
- DeepPCB'de kesim sınıflandırması yapan diğer çalışmalar (%98–99) projenin sonuçlarıyla aynı bantta. Ancak sınıf kümeleri (missing hole / kusursuz sınıfı), kesim yöntemi ve bölme protokolü farklı olduğu için yalnızca "kabaca aynı bantta" denebilir.

### Gaps
- PCB verisinde (DeepPCB/HRIPCB/DsPCBSD+) TIDE benzeri hata ayrıştırması yapan bir makale bulunamadı.
- Kesim sınıflandırması yapan DeepPCB çalışmalarının bölme protokolleri (kesim mi görüntü düzeyi mi) okunmadı. Karşılaştırma tablosuna konmadan önce her biri kontrol edilmeli.
- Hoiem ve ark. 2012'nin DOI'si doğrulanmadı.
