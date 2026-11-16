"""Istatistik yardimcilari: metrikler, ortalama/sapma, kesin McNemar testi, Holm duzeltmesi."""
import math
from math import comb

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def metrikler(gercek, tahmin):
    """Yuzde olarak accuracy ve macro precision/recall/F1 (train.py ile ayni tanim)."""
    p, r, f, _ = precision_recall_fscore_support(gercek, tahmin, average="macro", zero_division=0)
    return {"accuracy": 100 * accuracy_score(gercek, tahmin),
            "precision": 100 * p, "recall": 100 * r, "f1": 100 * f}


def ort_std(degerler):
    """Ortalama ve orneklem standart sapmasi (n-1). Tek deger varsa sapma nan."""
    a = np.asarray(degerler, dtype=float)
    return float(a.mean()), (float(a.std(ddof=1)) if len(a) > 1 else math.nan)


def mcnemar_kesin(b, c):
    """Kesin (binom) McNemar testi, iki yonlu.
    b: A dogru / B yanlis, c: A yanlis / B dogru.  p = min(1, 2 * P(X <= min(b, c))), X ~ Binom(b+c, 0.5)
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(pler):
    """Holm-Bonferroni duzeltmesi. Duzeltilmis p-degerlerini girdiyle ayni sirada dondurur."""
    m = len(pler)
    sira = sorted(range(m), key=lambda i: pler[i])
    duz, onceki = [0.0] * m, 0.0
    for adim, i in enumerate(sira):
        onceki = max(onceki, min(1.0, (m - adim) * pler[i]))
        duz[i] = onceki
    return duz
