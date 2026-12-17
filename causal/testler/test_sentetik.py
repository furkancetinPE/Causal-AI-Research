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


# --- E-ticaret A/B veri seti ---
from motor.dag_testi import dag_test_et  # noqa: E402
from ornekler import eticaret_ab  # noqa: E402


@pytest.fixture(scope="module")
def eticaret():
    df, gercek = eticaret_ab.uret()
    return df.drop(columns="musteri_id"), gercek


def test_ab_deneyi_ve_dogru_dag_gercek_etkiyi_bulur(eticaret):
    df, gercek = eticaret
    ab = df.groupby("ucretsiz_kargo").harcama_30g.mean().diff().iloc[-1]
    assert abs(ab - gercek["ucretsiz_kargo"]) < 4
    c = etki_tahmin_et(df, eticaret_ab.gercek_grafik(), "sadakat_uyesi", "harcama_30g", bootstrap=0)
    assert abs(c.etki - gercek["sadakat_uyesi"]) < 4


def test_dag_testi_yanlis_dagi_yakalar(eticaret):
    df, _ = eticaret
    assert not any(t.cigniyor for t in dag_test_et(df, eticaret_ab.gercek_grafik()))
    g = eticaret_ab.gercek_grafik()
    g.remove_edge("onceki_90g_harcama", "sadakat_uyesi")
    assert any(t.cigniyor for t in dag_test_et(df, g))
