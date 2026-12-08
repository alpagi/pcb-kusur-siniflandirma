#import "ortak.typ": *

#set document(title: "Altı Hafif Mimarinin PCB Kusur Sınıflandırmasında Aynı Koşullarda Karşılaştırılması",
              author: ("Beray Tezcan", "Yusuf Görkem Kızılay", "Alperen Ağırman"))
#set page(paper: "a4", margin: (x: 2.4cm, y: 2.5cm))
#set text(lang: "tr", size: 11pt)
#set par(justify: true, leading: 0.68em, spacing: 1.1em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set block(above: 1.6em, below: 0.9em)
#show figure: set block(above: 1.4em, below: 1.4em)
#show figure.caption: set text(size: 9.5pt)
#show figure.where(kind: table): set figure.caption(position: top)
#show link: set text(fill: rgb("#1f50b4"))

// ---- Kapak ----
#page(numbering: none)[
  #set text(hyphenate: false)
  #v(5cm)
  #align(center)[
    #text(18pt, weight: "bold")[Altı Hafif Mimarinin PCB Kusur Sınıflandırmasında \ Aynı Koşullarda Karşılaştırılması]
    #v(0.8cm)
    #text(14pt)[Final Ön Rapor]
    #v(2.5cm)
    #text(12pt)[Grup 4]
    #v(0.3cm)
    #text(12pt)[Beray Tezcan · Yusuf Görkem Kızılay · Alperen Ağırman]
    #v(3cm)
    #text(11pt)[8 Aralık 2026]
  ]
]

#set page(numbering: "1")
#counter(page).update(1)

#include "bolumler/00_ozet.typ"
#pagebreak()
#outline(title: "İçindekiler", indent: auto)
#pagebreak()

#include "bolumler/01_giris.typ"
#include "bolumler/02_literatur.typ"
#include "bolumler/03_yontem.typ"
#include "bolumler/04_sonuclar.typ"
#include "bolumler/05_tartisma.typ"
#include "bolumler/06_demo.typ"
#include "bolumler/07_sinirliliklar.typ"
#include "bolumler/08_sonuc.typ"
#include "bolumler/09_sorular.typ"

#bibliography("kaynaklar.bib", title: "Kaynakça", style: "ieee")

#pagebreak()
#set heading(numbering: "A.1", supplement: [Ek])
#counter(heading).update(0)
#include "bolumler/10_ekler.typ"
