"""Motorun doğru cevabı bulduğunu doğrulayan testler.  Çalıştır (causal/ içinden): pytest -q"""
import warnings

import pytest

from motor import analiz_et, etki_tahmin_et, kesfet
from ornekler.sentetik import GERCEK_ETKI, KADEMELER, gercek_grafik, uret

warnings.filterwarnings("ignore")
UZMAN = [("mevsim", "kampanya")]


@pytest.fixture(scope="module")
def df():
    return uret(n=3000, tohum=0)


def test_gercek_grafikle_etki_bulunur(df):
    c = etki_tahmin_et(df, gercek_grafik(), "kampanya", "satis", bootstrap=0)
    assert abs(c.etki - GERCEK_ETKI) < 0.5
    assert set(c.kontrol_edilenler) >= {"bolge", "mevsim"}


def test_kesif_uzman_bilgisiyle_tum_gercek_kenarlari_icerir(df):
    k = kesfet(df, kademeler=KADEMELER, zorunlu=UZMAN)
    assert k.tam_mi
    assert set(gercek_grafik().edges) <= set(k.grafik.edges)


def test_tam_hat_ve_curutme(df):
    s = analiz_et(df, "kampanya", "satis", kademeler=KADEMELER, zorunlu=UZMAN, tekrar=10)
    assert abs(s.cikarim.etki - GERCEK_ETKI) < 0.5
    assert s.curutme.gecen == 3


def test_karistirici_unutulursa_sonuc_bozulur(df):
    g = gercek_grafik()
    g.remove_edge("mevsim", "kampanya")
    c = etki_tahmin_et(df, g, "kampanya", "satis", bootstrap=0)
    assert abs(c.etki - GERCEK_ETKI) > 1.0
