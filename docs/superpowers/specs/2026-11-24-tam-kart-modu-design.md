# Alt proje 4: Demoda tam kart modu

Tarih: 24.11.2026 · Dal: `ek-ozellikler` · Hedef cihaz: diğer PC (Windows), geliştirme bu Mac

## Amaç

Canlı demoda tek tek kesilmiş kusurlar yerine DeepPCB test kartının tamamını göstermek. Karttaki
her kusur kutulanır, seçili model her kutuyu sınıflandırır, tahmin kutunun üstüne yazılır.
Kutular DeepPCB etiketlerinden gelir: model kusuru **bulmaz**, yalnızca sınıflandırır. Bu not
ekranda görünür.

## Ekranlar (hepsi 1280×720)

| Tuş | Ekran | İçerik |
|---|---|---|
| `k` | Kesim ↔ Kart | Mevcut demo (kesim modu) ile kart modu arasında geçiş |
| (kart modu) | Kart + panel | Solda kart 720×720; kutu yeşil = doğru, kırmızı = yanlış (+ "gercek: X"). Sağ panel: model, kart adı, kusur listesi, "7/8 dogru", toplam ms |
| `t` | Şablonla yan yana | Solda kusurlu kart (kutulu), sağda kusursuz şablon (`_temp.jpg`, kutu yerleri gri); altta özet satırı |
| `a` | 6 model birden | 3×2 ızgara; her hücrede aynı kart, o modelin yeşil/kırmızı kutuları, skor ve ms |
| `1`–`6` | Model | Kart + panel ve şablon ekranında seçili modeli değiştirir |
| `n`/boşluk, `p` | Kart | Sonraki / önceki kart. Kart modunda otomatik ilerleme yok |
| `q` | Çıkış | |

`t` ve `a` aç/kapa tuşlarıdır; ikisi aynı anda açık olamaz (sonra basılan geçerli).

## Doğruluk garantisi

- Kesim `prepare_deeppcb.crop_box` ile aynı ayarlarla (`min_side=64`, `margin=1.6`, 224, BICUBIC)
  yapılır; ön işleme `evaluate.on_isle`.
- Test: kart modundaki her kesimin girdisi `veri/test/<sinif>/<kart>_<i>.png`'den elde edilen
  girdiyle birebir aynı.
- Test: seed 42 ShuffleNetV2 ile birkaç kartta tahminler `cikti/tahminler.csv` ile aynı.

## Bileşenler

- `kart.py` (yeni): kart listesi (`test.txt`), etiket okuma, kesim, `Kusur`/`Kart`/`Sonuc`
  veri sınıfları, `kart_sonucu`, `skor`, üç çizim fonksiyonu. `demo.py`'ye bağımlı değildir.
- `demo.py`: `--pcb` (varsayılan `DeepPCB/PCBData`) ve `--haric` (varsayılan `44000020`)
  seçenekleri; mod durumu; kart modunda tuşlar; sonuçlar (kart, model) çiftine göre önbellekte.
  Kesim modu davranışı değişmez.

## Kararlar

- `44000020` kartı varsayılan olarak listeden çıkarılır (üzerine elle kutu/yazı çizilmiş).
- Ekrandaki yazılar ASCII (OpenCV Hershey yazı tipi Türkçe karakter göstermiyor).
- Kart modunda süre: seçili modelin karttaki tüm kesimler için toplam ONNX çalışma süresi.
- Model, kart modunda da seed 42 ONNX modelleridir (`cikti/`).

## Kapsam dışı

Tespit (kutuları modelin bulması), INT8 seçimi, Grad-CAM'in demoda gösterilmesi.

## Test

`tests/test_kart.py`: kart listesi ve hariç tutma, kesimlerin `veri/test` ile birebir aynılığı,
tahminlerin `tahminler.csv` ile aynılığı, çizim fonksiyonlarının 720×1280×3 uint8 döndürmesi,
`skor`. Gerçek veri gerektiren testler `DeepPCB/` ya da `veri/` yoksa atlanır.
Son adım: kullanıcıyla bu Mac'te elle deneme; Windows denemesi diğer PC'de.

## Revizyon (24.11.2026, kullanıcı isteği)

Ayrı kart modu (`k`) kaldırıldı. Kullanıcı ayrı ekran açılmasını istemedi; ilk ekran zenginleştirildi:
tek pencere 1280×720, solda kesim, ortada kusurun geldiği kart (gösterilen kusur kalın renkli kutu,
diğerleri ince gri), sağ üstte tahmin, sağ altta 6 model karşılaştırması. `t` (şablon) ve `a`
(6 model) aynı pencerede, aynı boyutta açılır/kapanır; açıkken otomatik ilerleme durur. `p` önceki
görüntü. `44000020` kesimleri ana ekrandan da çıkarıldı.
