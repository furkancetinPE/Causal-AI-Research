"""Nedensel motor: veri -> keşif -> çıkarım -> çürütme -> rapor.

Dil modeli değildir; eğitilmez. Her soruda veriyi yeniden analiz eder.
"""
from .veri import veri_oku
from .kesif import kesfet, KesifSonucu
from .cikarim import etki_tahmin_et, CikarimSonucu
from .curutme import curut, CurutmeSonucu
from .hat import analiz_et, AnalizSonucu

__all__ = [
    "veri_oku", "kesfet", "KesifSonucu", "etki_tahmin_et", "CikarimSonucu",
    "curut", "CurutmeSonucu", "analiz_et", "AnalizSonucu",
]
