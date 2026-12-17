"""Doğru cevabı bilinen sentetik veri: motoru test etmenin tek güvenilir yolu.

Gerçek dünyada "kampanya satışı gerçekte ne kadar artırdı?" sorusunun cevabını
bilmeyiz. Burada veriyi biz ürettiğimiz için biliyoruz; motorun bulduğu
sayıyı gerçek sayıyla karşılaştırabiliriz.

Grafik (bir perakende zinciri):
    bolge  -> kampanya, bolge  -> satis      (karıştırıcı: büyük bölgeye daha çok kampanya)
    mevsim -> kampanya, mevsim -> satis      (karıştırıcı: bayram dönemi)
    kampanya -> ziyaret -> satis             (aracı: kampanya mağaza ziyaretini artırır)
    kampanya -> satis                        (doğrudan etki)
    rakip  -> satis                          (sadece sonucu etkiler)
"""
import networkx as nx
import numpy as np
import pandas as pd

DOGRUDAN = 4.0          # kampanya -> satis
KAMPANYA_ZIYARET = 2.0  # kampanya -> ziyaret
ZIYARET_SATIS = 3.0     # ziyaret -> satis
GERCEK_ETKI = DOGRUDAN + KAMPANYA_ZIYARET * ZIYARET_SATIS  # toplam etki = 10

KADEMELER = [["bolge", "mevsim", "rakip"], ["kampanya"], ["ziyaret"], ["satis"]]


def gercek_grafik() -> nx.DiGraph:
    return nx.DiGraph([
        ("bolge", "kampanya"), ("bolge", "satis"),
        ("mevsim", "kampanya"), ("mevsim", "satis"),
        ("kampanya", "ziyaret"), ("ziyaret", "satis"),
        ("kampanya", "satis"), ("rakip", "satis"),
    ])


def uret(n: int = 3000, tohum: int = 0) -> pd.DataFrame:
    r = np.random.default_rng(tohum)
    bolge = r.normal(0, 1, n)
    mevsim = r.normal(0, 1, n)
    rakip = r.normal(0, 1, n)
    olasilik = 1 / (1 + np.exp(-(1.2 * bolge + 1.0 * mevsim)))
    kampanya = r.binomial(1, olasilik).astype(float)
    ziyaret = KAMPANYA_ZIYARET * kampanya + 0.8 * bolge + r.normal(0, 1, n)
    satis = (DOGRUDAN * kampanya + ZIYARET_SATIS * ziyaret + 5.0 * bolge
             + 4.0 * mevsim - 2.0 * rakip + r.normal(0, 2, n))
    return pd.DataFrame({"bolge": bolge, "mevsim": mevsim, "rakip": rakip,
                         "kampanya": kampanya, "ziyaret": ziyaret, "satis": satis})


if __name__ == "__main__":
    yol = "ornekler/sentetik_perakende.csv"
    uret().to_csv(yol, index=False)
    print(f"{yol} yazıldı. Gerçek toplam etki: {GERCEK_ETKI}")
