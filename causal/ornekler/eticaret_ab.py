"""Örnek "kaliteli" nedensel veri seti: bir e-ticaret şirketinde A/B deneyi + gözlemsel veri.

Hikaye (kurgusal):
  Kasım 2026'da 20.000 müşteriye 30 gün boyunca ÜCRETSİZ KARGO teklifi deneyi yapıldı.
  Atama yazı-tura ile (rastgele) yapıldı: bu bir A/B deneyi.
  Aynı dönemde müşteriler SADAKAT PROGRAMI'na kendi istekleriyle katılabiliyordu.
  Bu ise gözlemsel: kim katılacağına müşteri karar verdi, biz değil.

Veri üretim mekanizması (DAG). Bu dosya "doğanın" kendisi; gerçek hayatta görmeyiz:

    yas ─────────────► mobil
    uyelik_suresi_ay ─► onceki_90g_harcama ◄─ buyuksehir
    onceki_90g_harcama, uyelik_suresi_ay, mobil ─► sadakat_uyesi      (kendi seçimi -> karıştırıcılar)
    ucretsiz_kargo  (yazı-tura, hiçbir şey onu etkilemez)
    ucretsiz_kargo, sadakat_uyesi, onceki_90g_harcama, mobil ─► siparis_sayisi_30g
    siparis_sayisi_30g, buyuksehir, sadakat_uyesi ─► harcama_30g

Gerçek etkiler (analitik olarak hesaplanır, aşağıda GERCEK sözlüğünde):
    ucretsiz_kargo -> harcama_30g : sadece daha çok sipariş üzerinden (aracı)
    sadakat_uyesi  -> harcama_30g : sipariş üzerinden + doğrudan 20 TL (üye indirimi sonrası net)
"""
import networkx as nx
import numpy as np
import pandas as pd

KARGO_SIPARIS = 0.40    # ücretsiz kargo 30 günde ortalama +0,4 sipariş
SADAKAT_SIPARIS = 0.30  # sadakat üyeliği +0,3 sipariş
SADAKAT_DOGRUDAN = 20.0  # TL


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def uret(n: int = 20_000, tohum: int = 7) -> tuple[pd.DataFrame, dict]:
    r = np.random.default_rng(tohum)

    # --- Deney öncesi (pre-treatment) özellikler: atamadan ÖNCE ölçülmüş ---
    yas = r.integers(18, 71, n)
    buyuksehir = r.binomial(1, 0.6, n)
    mobil = r.binomial(1, _sigmoid(1.2 - 0.05 * (yas - 35)))
    uyelik = np.round(r.gamma(2.0, 12.0, n), 1)
    onceki = np.round(np.clip(250 + 9 * uyelik + 180 * buyuksehir + r.normal(0, 150, n), 0, None), 2)

    # --- Tedavi 1: RASTGELE atanmış ücretsiz kargo (A/B) ---
    kargo = r.binomial(1, 0.5, n)

    # --- Tedavi 2: KENDİ SEÇİLEN sadakat programı (gözlemsel) ---
    sadakat = r.binomial(1, _sigmoid(-3.0 + 0.004 * onceki + 0.03 * uyelik + 0.6 * mobil))

    # --- Sonuçlar (deney sonrası 30 gün) ---
    sepet_ort = 110 + 25 * buyuksehir                      # sipariş başı ortalama tutar
    lam = 0.6 + 0.0015 * onceki + KARGO_SIPARIS * kargo + SADAKAT_SIPARIS * sadakat + 0.2 * mobil
    siparis = r.poisson(lam)
    harcama = np.round(np.clip(siparis * sepet_ort + SADAKAT_DOGRUDAN * sadakat
                               + r.normal(0, 40, n), 0, None), 2)

    df = pd.DataFrame({
        "musteri_id": np.arange(100_001, 100_001 + n),
        "yas": yas, "buyuksehir": buyuksehir, "mobil": mobil,
        "uyelik_suresi_ay": uyelik, "onceki_90g_harcama": onceki,
        "ucretsiz_kargo": kargo, "sadakat_uyesi": sadakat,
        "siparis_sayisi_30g": siparis, "harcama_30g": harcama,
    })
    # Kırpma (clip) yüzünden çok küçük sapma olabilir; gerçek etki beklenen değerden:
    gercek = {
        "ucretsiz_kargo": float(np.mean(KARGO_SIPARIS * sepet_ort)),
        "sadakat_uyesi": float(np.mean(SADAKAT_SIPARIS * sepet_ort) + SADAKAT_DOGRUDAN),
    }
    return df, gercek


def gercek_grafik() -> nx.DiGraph:
    return nx.DiGraph([
        ("yas", "mobil"),
        ("uyelik_suresi_ay", "onceki_90g_harcama"), ("buyuksehir", "onceki_90g_harcama"),
        ("onceki_90g_harcama", "sadakat_uyesi"), ("uyelik_suresi_ay", "sadakat_uyesi"),
        ("mobil", "sadakat_uyesi"),
        ("ucretsiz_kargo", "siparis_sayisi_30g"), ("sadakat_uyesi", "siparis_sayisi_30g"),
        ("onceki_90g_harcama", "siparis_sayisi_30g"), ("mobil", "siparis_sayisi_30g"),
        ("siparis_sayisi_30g", "harcama_30g"), ("buyuksehir", "harcama_30g"),
        ("sadakat_uyesi", "harcama_30g"),
    ])


if __name__ == "__main__":
    import sys
    yol = sys.argv[1] if len(sys.argv) > 1 else "eticaret_ab_deneyi.csv"
    df, gercek = uret()
    df.to_csv(yol, index=False)
    print(f"{yol}: {len(df)} satır. Gerçek etkiler: {gercek}")
