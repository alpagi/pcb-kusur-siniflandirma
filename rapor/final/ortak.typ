// Tum bolumlerin paylastigi veriler ve tablolar. Sayilar rapor/sekiller.py'nin urettigi
// sayilar.json'dan gelir; elle sayi yazma.
#let S = json("/rapor/final/veri/sayilar.json")
// Demo ekranlarinda cizilen sayilar; yalnizca demo ekranlariyla birlikte yeniden yazilir.
#let D = json("/rapor/final/veri/demo.json")
// Hiz degerlerinin isareti (tablo basliklarinda); altyazilarda ayni isaretle aciklanir.
#let onolcum = [\*]
// Hiz olcum kosulu: hiz degeri veren her altyazi ve cumle bunu kullanir. Kesin olcumden sonra
// yalnizca bu satir ve rapor/sekiller.py HIZ_NOTU degistirilir (bkz. CLAUDE.md Yapilacaklar).
#let hiz-notu = "ön ölçüm: Apple M3, pilde"
#let Hiz-notu = { let c = hiz-notu.clusters(); upper(c.first()) + c.slice(1).join() }
// Olcum cihazinin adi (benchmark.json'dan), Turkce yazimla.
#let cihaz = S.cihaz.replace("cekirdek", "çekirdek").replace("Darwin", "macOS")

#let binlik(n) = {
  let t = str(n)
  let k = t.len()
  range(k).map(i => (if i > 0 and calc.rem(k - i, 3) == 0 { "." } else { "" }) + t.at(i)).join()
}

#let _baslik(..h) = table.header(..h.pos().map(x => text(weight: "bold", x)))
#let _ayar = (stroke: none, inset: (x: 5pt, y: 3.5pt))
// Kucuk yazili tablo govdesi ve tablo alti notu (Bolum 2 ve 5 literatur tablolari).
#let _kucuk(govde) = { set text(size: 8.5pt); set par(justify: false); govde }
#let _not(icerik) = align(left, text(size: 8pt, icerik))

#let dogruluk-tablosu() = table(
  .._ayar, columns: 5, align: (left, center, center, center, center),
  table.hline(),
  _baslik([Model], [Accuracy (%)], [Precision (%)], [Recall (%)], [Macro-F1 (%)]),
  table.hline(stroke: 0.5pt),
  ..S.ana.map(r => (r.model, r.acc, r.precision, r.recall, r.f1)).flatten(),
  table.hline(),
)

#let verim-tablosu() = table(
  .._ayar, columns: 5, align: (left, center, center, center, center),
  table.hline(),
  _baslik([Model], [Parametre (M)], [Boyut (MB)], [Süre (ms)#onolcum], [FPS#onolcum]),
  table.hline(stroke: 0.5pt),
  ..S.ana.map(r => (r.model, r.params, r.boyut, r.ms, r.fps)).flatten(),
  table.hline(),
)

#let haric-tablosu() = {
  // Orijinal test dogrulugu model adiyla eslenir (sira farkina karsi).
  let orij(m) = S.ana.find(r => r.model == m).acc
  table(
    .._ayar, columns: 3, align: (left, center, center),
    table.hline(),
    _baslik([Model], [Acc, orijinal test (%)], [Acc, 44000020 hariç (%)]),
    table.hline(stroke: 0.5pt),
    ..S.haric.map(r => (r.model, orij(r.model), r.acc)).flatten(),
    table.hline(),
  )
}

#let recall-tablosu() = table(
  .._ayar, columns: 1 + S.siniflar.len(), align: (left,) + (center,) * S.siniflar.len(),
  table.hline(),
  _baslik([Model], ..S.siniflar.map(s => [#s])),
  table.hline(stroke: 0.5pt),
  ..S.recall_sinif.pairs().map(((m, d)) => (m,) + S.siniflar.map(s => d.at(s))).flatten(),
  table.hline(),
)

#let kume-tablosu() = table(
  .._ayar, columns: 3 + S.siniflar.len(), align: (left,) + (center,) * (2 + S.siniflar.len()),
  table.hline(),
  _baslik([Küme], [Görüntü], [Toplam kusur], ..S.siniflar.map(s => [#s])),
  table.hline(stroke: 0.5pt),
  ..("train", "val", "test").map(k => {
    let d = S.kume.at(k)
    (k, binlik(d.goruntu), binlik(d.toplam)) + S.siniflar.map(s => binlik(d.at(s)))
  }).flatten(),
  table.hline(),
)
