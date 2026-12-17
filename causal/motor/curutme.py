"""Bağışıklık sistemi: sonucu çürütmeye çalışan testler.

Hocanın üç sorusu:
  güvenli mi?      -> plasebo tedavi:   etki ~0'a düşmeli
  hassas mı?       -> rastgele ortak neden: etki pek değişmemeli
  tek defalık mı?  -> veri alt kümesi:  etki benzer kalmalı
"""
from dataclasses import dataclass

from .cikarim import CikarimSonucu


@dataclass
class Test:
    ad: str
    soru: str
    yeni_etki: float
    gecti: bool
    aciklama: str


@dataclass
class CurutmeSonucu:
    testler: list[Test]

    @property
    def gecen(self) -> int:
        return sum(t.gecti for t in self.testler)


def curut(c: CikarimSonucu, tekrar: int = 50, tolerans: float = 0.15) -> CurutmeSonucu:
    """Üç standart DoWhy çürütme testini çalıştırır.

    tolerans: etkinin göreli olarak ne kadar oynayabileceği (0.15 = %15).
    """
    m, tanim, tahmin, etki = c.model, c.tanim, c.tahmin, c.etki
    olcek = max(abs(etki), 1e-9)
    testler = []

    r = m.refute_estimate(tanim, tahmin, method_name="placebo_treatment_refuter",
                          placebo_type="permute", num_simulations=tekrar)
    yeni = float(r.new_effect)
    testler.append(Test("plasebo", "Güvenli mi?", yeni, abs(yeni) < tolerans * olcek,
                        "Tedavi rastgele karıştırıldı; gerçek etki varsa sıfıra düşmeli."))

    r = m.refute_estimate(tanim, tahmin, method_name="random_common_cause", num_simulations=tekrar)
    yeni = float(r.new_effect)
    testler.append(Test("rastgele_ortak_neden", "Hassas mı?", yeni,
                        abs(yeni - etki) < tolerans * olcek,
                        "Veriye rastgele bir karıştırıcı eklendi; etki değişmemeli."))

    r = m.refute_estimate(tanim, tahmin, method_name="data_subset_refuter",
                          subset_fraction=0.8, num_simulations=tekrar)
    yeni = float(r.new_effect)
    testler.append(Test("veri_alt_kumesi", "Tek defalık mı?", yeni,
                        abs(yeni - etki) < tolerans * olcek,
                        "Verinin rastgele %80'iyle tekrarlandı; etki benzer kalmalı."))

    return CurutmeSonucu(testler)
