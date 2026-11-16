import math

import pytest

from istatistik import holm, mcnemar_kesin, metrikler, ort_std


def test_metrikler_elle_hesaplanan():
    m = metrikler(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert m["accuracy"] == pytest.approx(75.0)
    assert m["precision"] == pytest.approx(100 * (1 + 2 / 3) / 2)
    assert m["recall"] == pytest.approx(75.0)
    assert m["f1"] == pytest.approx(100 * (2 / 3 + 0.8) / 2)


def test_ort_std():
    assert ort_std([98.0, 99.0, 100.0]) == pytest.approx((99.0, 1.0))
    ort, std = ort_std([98.5])
    assert ort == 98.5 and math.isnan(std)


@pytest.mark.parametrize("b,c,p", [(0, 0, 1.0), (0, 6, 0.03125), (6, 0, 0.03125),
                                   (5, 5, 1.0), (1, 9, 2 * 11 / 1024)])
def test_mcnemar_kesin(b, c, p):
    assert mcnemar_kesin(b, c) == pytest.approx(p)


def test_holm():
    assert holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert holm([0.6, 0.9]) == pytest.approx([1.0, 1.0])
