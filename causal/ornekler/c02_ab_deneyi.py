"""A/B deneyi ve gözlemsel verinin aynı veri setinde karşılaştırılması.

Çalıştır (causal/ içinden):  python -m ornekler.c02_ab_deneyi

Beş ders:
  1. Rastgele atama çalıştı mı? Denge kontrolü.
  2. A/B deneyinde etki = iki grubun ortalama farkı. DAG gerekmez.
  3. Aracıyı (sipariş sayısı) kontrol etmek etkiyi yok eder: yaygın hata.
  4. Kendi seçilen sadakat programında saf fark yanıltır; doğru DAG düzeltir, yanlış DAG düzeltemez.
  5. DAG testi, yanlış DAG'ı veriyle yakalar (çürütme testleri yakalamamıştı, bkz. c01).
"""
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

from motor.cikarim import etki_tahmin_et  # noqa: E402
from motor.dag_testi import dag_test_et  # noqa: E402
from ornekler.eticaret_ab import gercek_grafik, uret  # noqa: E402

df, GERCEK = uret()
veri = df.drop(columns="musteri_id")
ONCE = ["yas", "buyuksehir", "mobil", "uyelik_suresi_ay", "onceki_90g_harcama"]

print("1) RASTGELE ATAMA ÇALIŞTI MI? (standartlaştırılmış ortalama farkı, |SMD| < 0.1 iyi)")
for s in ONCE:
    a, b = df[df.ucretsiz_kargo == 1][s], df[df.ucretsiz_kargo == 0][s]
    smd = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    print(f"   {s:<22} SMD = {smd:+.3f}")

print("\n2) A/B DENEYİ: ücretsiz kargonun 30 günlük harcamaya etkisi")
m = smf.ols("harcama_30g ~ ucretsiz_kargo", data=df).fit()
alt, ust = m.conf_int().loc["ucretsiz_kargo"]
print(f"   Fark: {m.params['ucretsiz_kargo']:.1f} TL  (%95 GA {alt:.1f} ile {ust:.1f})   gerçek: {GERCEK['ucretsiz_kargo']:.1f} TL")
m2 = smf.ols("harcama_30g ~ ucretsiz_kargo + " + " + ".join(ONCE), data=df).fit()
alt2, ust2 = m2.conf_int().loc["ucretsiz_kargo"]
print(f"   Deney öncesi değişkenlerle ayarlı: {m2.params['ucretsiz_kargo']:.1f} TL  "
      f"(%95 GA {alt2:.1f} ile {ust2:.1f})  <- aynı tahmin, daha dar aralık")

print("\n3) HATA: aracı değişkeni (siparis_sayisi_30g) kontrol etmek")
m3 = smf.ols("harcama_30g ~ ucretsiz_kargo + siparis_sayisi_30g", data=df).fit()
print(f"   Etki: {m3.params['ucretsiz_kargo']:.1f} TL  <- etki siparişten geçtiği için kayboldu")

print("\n4) GÖZLEMSEL: sadakat programının etkisi (müşteri kendi seçti)")
fark = df.groupby("sadakat_uyesi").harcama_30g.mean().diff().iloc[-1]
print(f"   Saf fark:          {fark:6.1f} TL  <- zaten çok harcayanlar üye oluyor")
dogru = etki_tahmin_et(veri, gercek_grafik(), "sadakat_uyesi", "harcama_30g", bootstrap=0)
print(f"   Doğru DAG ile:     {dogru.etki:6.1f} TL  (kontrol: {dogru.kontrol_edilenler})")
yanlis_g = gercek_grafik()
yanlis_g.remove_edge("onceki_90g_harcama", "sadakat_uyesi")
yanlis = etki_tahmin_et(veri, yanlis_g, "sadakat_uyesi", "harcama_30g", bootstrap=0)
print(f"   Yanlış DAG ile:    {yanlis.etki:6.1f} TL  (onceki_90g_harcama -> sadakat_uyesi oku unutuldu)")
print(f"   Gerçek:            {GERCEK['sadakat_uyesi']:6.1f} TL")

print("\n5) DAG'I VERİYLE SINAMAK (eksik okların bağımsızlık iddiaları)")
for ad, g in [("Doğru DAG", gercek_grafik()), ("Yanlış DAG", yanlis_g)]:
    testler = dag_test_et(veri, g)
    cig = [t for t in testler if t.cigniyor]
    print(f"   {ad}: {len(testler)} iddia test edildi, {len(cig)} tanesi veriyle çelişiyor")
    for t in cig[:2]:
        print(f"      {t.x} ⟂ {t.y} | {t.kosul}  değil: kısmi korelasyon {t.kismi_korelasyon:+.2f}")
