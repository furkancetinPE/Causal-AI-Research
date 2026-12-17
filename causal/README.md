# Nedensel motor (causal/)

Colossal'ın dil modeli tarafından ayrı, CPU'da çalışan nedensel analiz motoru.
Eğitilmez; her soruda veriyi yeniden analiz eder:

```
veri (CSV/Excel) -> keşif (causal-learn, PC) -> uzman düzeltmesi -> çıkarım (DoWhy) -> çürütme -> kısa rapor
     gözler             sezgi                     hafıza              ön beyin          bağışıklık
```

Kural: **sayıları motor üretir, dil modeli sadece konuşur.**

## Kurulum

Windows (PowerShell), repo kökünden:

```powershell
py -3.12 -m venv .venv-causal
.\.venv-causal\Scripts\Activate.ps1
pip install -r causal\requirements.txt
cd causal
pytest                       # 6 test, ~10 sn
python -m ornekler.c01_ilk_analiz
```

Linux / WSL2:

```bash
python3 -m venv .venv-causal && source .venv-causal/bin/activate
pip install -r causal/requirements.txt
cd causal && pytest && python -m ornekler.c01_ilk_analiz
```

GPU gerekmez. Ayrı bir sanal ortam önerilir; PyTorch ortamına karışmasın.

## Klasörler

| Dosya | Organ | Ne yapar |
|---|---|---|
| `motor/veri.py` | Gözler | CSV/Excel okur, eksik satırları atar, kategorikleri 0/1 kodlar |
| `motor/kesif.py` | Sezgi | PC algoritmasıyla DAG taslağı; kademe (zaman sırası), zorunlu ve yasak kenar alır |
| `motor/cikarim.py` | Ön beyin | DoWhy ile tanımlama + etki tahmini + bootstrap güven aralığı |
| `motor/curutme.py` | Bağışıklık | Plasebo, rastgele ortak neden, veri alt kümesi testleri |
| `motor/hat.py` | Hepsi | Uçtan uca hat ve komut satırı |
| `ornekler/sentetik.py` | Test | Gerçek etkisi bilinen (10.0) perakende verisi üretir |
| `ornekler/c01_ilk_analiz.py` | Ders | Korelasyon, otomatik keşif, çürütmenin sınırı, uzman düzeltmesi |
| `ornekler/eticaret_ab.py` | Veri | E-ticaret A/B deneyi (ücretsiz kargo) + gözlemsel sadakat programı, 20.000 müşteri |
| `ornekler/c02_ab_deneyi.py` | Ders | Denge kontrolü, A/B etkisi, aracı hatası, doğru/yanlış DAG, DAG testi |
| `motor/dag_testi.py` | Bağışıklık | DAG'ın bağımsızlık iddialarını veride test eder |
| `testler/` | | pytest |

## Kendi verinle

```bash
python -m motor.hat veri.csv --tedavi kampanya --sonuc satis \
    --kademe "bolge,mevsim,rakip" --kademe kampanya --kademe ziyaret --kademe satis \
    --zorunlu "mevsim,kampanya"
```

`--kademe`: zaman sırası, önce olandan sonra olana. Sonraki kademe öncekine neden olamaz.
`--zorunlu` / `--yasak`: uzmanın bildiği kenarlar (`neden,sonuç`).
`--yontem`: `backdoor.linear_regression` (varsayılan), `backdoor.propensity_score_weighting`,
`backdoor.econml.dml.LinearDML` gibi.

## İlk örneğin öğrettiği

`python -m ornekler.c01_ilk_analiz` çıktısında:

1. Saf korelasyon gerçek etkiden (10.0) çok uzak çıkar.
2. Otomatik keşif `mevsim -> kampanya` kenarını kaçırır, etki 11.9 bulunur.
3. **Bu yanlış sonuç üç çürütme testini de geçer.** Çürütme yanlış grafiği yakalamaz; bu yüzden uzman şart.
4. Uzman tek kenarı ekleyince etki 9.95 bulunur.
