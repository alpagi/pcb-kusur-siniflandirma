"""Derlenen rapordaki ana tablo degerlerini analiz/*.csv ile karsilastirir.

Calistirma (proje kokunden):
    .venv/bin/python -m rapor.kontrol rapor/final/PCB_final_on_rapor.pdf
"""
import re
import sys

from rapor.sekiller import csv_oku, ort_std


def normalize(metin):
    metin = re.sub(r"\s*±\s*", " ± ", metin.replace(" ", " "))
    return re.sub(r"\s+", " ", metin).strip()


def beklenen_degerler(ana, haric):
    b = []
    for r in ana:
        b.append((r["model"], "acc", ort_std(r["accuracy_ort"], r["accuracy_std"])))
        b.append((r["model"], "f1", ort_std(r["f1_ort"], r["f1_std"])))
    for r in haric:
        b.append((r["model"], "acc (44000020 hariç)", ort_std(r["accuracy_ort"], r["accuracy_std"])))
    return b


def eksik_degerler(metin, beklenen):
    n = normalize(metin)
    return [(m, ad, d) for m, ad, d in beklenen if d not in n]


def main():
    from pypdf import PdfReader

    yol = sys.argv[1] if len(sys.argv) > 1 else "rapor/final/PCB_final_on_rapor.pdf"
    metin = "\n".join(s.extract_text() or "" for s in PdfReader(yol).pages)
    beklenen = beklenen_degerler(csv_oku("analiz/ana_tablo.csv"), csv_oku("analiz/ana_tablo_haric.csv"))
    eksik = eksik_degerler(metin, beklenen)
    for m, ad, d in eksik:
        print(f"EKSIK: {m} {ad} = {d}")
    print(f"{len(beklenen) - len(eksik)}/{len(beklenen)} deger raporda bulundu")
    sys.exit(1 if eksik else 0)


if __name__ == "__main__":
    main()
