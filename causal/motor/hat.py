"""Tüm hat: veri -> keşif -> (insan onayı) -> çıkarım -> çürütme -> kısa rapor.

Komut satırı:
  python -m motor.hat veri.csv --tedavi kampanya --sonuc satis \
      --kademe "bolge,mevsim,rakip" --kademe "kampanya" --kademe "ziyaret" --kademe "satis" \
      --zorunlu "mevsim,kampanya"
"""
import argparse
from dataclasses import dataclass

import networkx as nx
import pandas as pd

from .cikarim import CikarimSonucu, etki_tahmin_et
from .curutme import CurutmeSonucu, curut
from .kesif import KesifSonucu, kesfet
from .veri import veri_oku


@dataclass
class AnalizSonucu:
    kesif: KesifSonucu
    cikarim: CikarimSonucu
    curutme: CurutmeSonucu

    def rapor(self) -> str:
        c, k = self.cikarim, self.curutme
        ga = f" (%95 güven aralığı {c.guven_araligi[0]:.2f} ile {c.guven_araligi[1]:.2f})" if c.guven_araligi else ""
        satirlar = [
            "=== KISA RAPOR ===",
            f"Bulgu: {c.model._treatment[0]} -> {c.model._outcome[0]} etkisi {c.etki:.2f}{ga}.",
            f"Güven: {k.gecen}/{len(k.testler)} çürütme testi geçti.",
        ]
        for t in k.testler:
            satirlar.append(f"  [{'GEÇTİ' if t.gecti else 'KALDI'}] {t.soru:<16} {t.ad}: yeni etki {t.yeni_etki:.2f}")
        satirlar += [
            f"Varsayım: kontrol edilen karıştırıcılar {c.kontrol_edilenler}; "
            "ölçülmemiş başka ortak neden olmadığı varsayıldı.",
            f"Yöntem: {c.yontem}",
            "Kullanılan grafik:",
            "\n".join(f"  {a} -> {b}" for a, b in c.model._graph._graph.edges),
        ]
        return "\n".join(satirlar)


def analiz_et(
    df: pd.DataFrame,
    tedavi: str,
    sonuc: str,
    grafik: nx.DiGraph | None = None,
    kademeler: list[list[str]] | None = None,
    yasak: list[tuple[str, str]] | None = None,
    zorunlu: list[tuple[str, str]] | None = None,
    yontem: str = "backdoor.linear_regression",
    alfa: float = 0.01,
    tekrar: int = 50,
) -> AnalizSonucu:
    kesif = kesfet(df, alfa=alfa, kademeler=kademeler, yasak=yasak, zorunlu=zorunlu)
    if grafik is None:
        if not kesif.tam_mi:
            raise ValueError(
                "Keşif bazı kenarların yönünü bulamadı. Kademe bilgisi ekle ya da "
                "grafiği elle ver:\n" + kesif.ozet())
        grafik = kesif.grafik
    cik = etki_tahmin_et(df, grafik, tedavi, sonuc, yontem=yontem)
    return AnalizSonucu(kesif, cik, curut(cik, tekrar=tekrar))


def main() -> None:
    p = argparse.ArgumentParser(description="Nedensel motor")
    p.add_argument("dosya")
    p.add_argument("--tedavi", required=True)
    p.add_argument("--sonuc", required=True)
    p.add_argument("--kademe", action="append", default=[],
                   help="Virgülle ayrılmış sütunlar; zaman sırasıyla birden çok kez ver")
    p.add_argument("--zorunlu", action="append", default=[], help="neden,sonuc  (birden çok kez)")
    p.add_argument("--yasak", action="append", default=[], help="neden,sonuc  (birden çok kez)")
    p.add_argument("--yontem", default="backdoor.linear_regression")
    p.add_argument("--alfa", type=float, default=0.01)
    a = p.parse_args()

    df = veri_oku(a.dosya)
    kademeler = [k.split(",") for k in a.kademe] or None
    cift = lambda xs: [tuple(x.split(",")) for x in xs] or None
    s = analiz_et(df, a.tedavi, a.sonuc, kademeler=kademeler, yasak=cift(a.yasak),
                  zorunlu=cift(a.zorunlu), yontem=a.yontem, alfa=a.alfa)
    print("Keşfedilen grafik:\n" + s.kesif.ozet() + "\n")
    print(s.rapor())


if __name__ == "__main__":
    main()
