"""İlk uçtan uca analiz: doğru cevabı bildiğimiz veride motoru sınamak.

Çalıştır (causal/ klasöründen):  python -m ornekler.c01_ilk_analiz

Dört ders çıkar:
  1. Saf korelasyon yanıltır.
  2. Otomatik keşif bir kenarı kaçırır ve etki yanlış çıkar.
  3. Yanlış grafikle bile üç çürütme testi GEÇER. Çürütme, yanlış DAG'ı yakalamaz.
  4. Uzman tek bir kenarı düzeltince doğru cevaba ulaşılır.
"""
import warnings

warnings.filterwarnings("ignore")

from motor import analiz_et  # noqa: E402
from ornekler.sentetik import GERCEK_ETKI, KADEMELER, gercek_grafik, uret  # noqa: E402

df = uret()

print("1) SAF KORELASYON")
saf = df[df.kampanya == 1].satis.mean() - df[df.kampanya == 0].satis.mean()
print(f"   Kampanyalı - kampanyasız ortalama satış farkı: {saf:.2f}")
print(f"   Gerçek nedensel etki:                          {GERCEK_ETKI:.2f}\n")

print("2) OTOMATİK KEŞİF (sadece zaman sırası verildi)")
oto = analiz_et(df, "kampanya", "satis", kademeler=KADEMELER, tekrar=20)
gercek, bulunan = set(gercek_grafik().edges), set(oto.kesif.grafik.edges)
print(f"   Kaçan kenar: {sorted(gercek - bulunan)}, fazladan: {sorted(bulunan - gercek)}")
print(oto.rapor().replace("\n", "\n   "))
print(f"   Hata: {abs(oto.cikarim.etki - GERCEK_ETKI):.2f}\n")

print("3) DERS: yukarıda çürütme testleri geçti ama sonuç yanlış. Testler yanlış grafiği görmez.\n")

print("4) UZMAN DÜZELTMESİ: 'bayram dönemi kampanya kararını etkiler' -> mevsim -> kampanya")
uz = analiz_et(df, "kampanya", "satis", kademeler=KADEMELER,
               zorunlu=[("mevsim", "kampanya")], tekrar=20)
print(uz.rapor().replace("\n", "\n   "))
print(f"   Hata: {abs(uz.cikarim.etki - GERCEK_ETKI):.2f}")
