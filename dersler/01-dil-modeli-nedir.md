# Ders 1: Dil modeli nedir?

> Hedef: Bu dersin sonunda GPT-2'nin (ve Claude, GPT-4 gibi tüm büyük modellerin) aslında tek bir şey yaptığını anlayacak ve o tek şeyi yapan en basit modeli kendi elinle eğitmiş olacaksın.
> Kod: `kod/ders01_bigram.py`

---

## 1.1 Tek cümlelik tanım

Bir dil modeli, **şimdiye kadar görülen metne bakıp bir sonraki parçanın ne olacağına dair bir olasılık dağılımı üreten** fonksiyondur.

"Bugün hava çok" → { "güzel": %31, "sıcak": %22, "soğuk": %18, ... }

Hepsi bu. Sohbet etmek, kod yazmak, akıl yürütmek gibi davranışların tamamı, bu tek işin çok büyük ölçekte ve çok iyi yapılmasından ortaya çıkıyor. GPT-2 ile Claude arasındaki fark *görevde* değil; ölçekte (parametre, veri, hesaplama) ve eğitim sonrası aşamalarda (talimat takibi, RLHF vb.).

## 1.2 Token: modelin gördüğü "harfler"

Bilgisayar metni değil, sayıları işler. O yüzden metni önce parçalara (**token**) bölüp her parçaya bir numara veririz:

| Yöntem | "merhaba dünya" | Sözlük büyüklüğü | Sorun |
|---|---|---|---|
| Karakter | m,e,r,h,a,b,a, ,d,ü,n,y,a → 13 token | ~100 | Diziler çok uzun olur |
| Kelime | merhaba, dünya → 2 token | milyonlar | Görülmemiş kelime = bilinmeyen |
| **BPE (GPT-2)** | (temsili) merh, aba, d, ün, ya → birkaç token | 50.257 | Dengeli; Ders 2'nin konusu |

Bu derste en basitini, **karakter** seviyesini kullanıyoruz. Önemli olan fikir: metin → tamsayı dizisi.

## 1.3 Eğitim verisi kendiliğinden etiketli

Bir metin parçasını alıp bir adım kaydırınca hem girdiyi hem doğru cevabı elde ederiz:

```
metin : " merhaba"
girdi : [ ' ', m, e, r, h, a, b ]
hedef : [  m , e, r, h, a, b, a ]
```

Tek bir 8 karakterlik parça aslında 7 ayrı eğitim örneği içerir: " " görülünce "m" gelmeli, " m" görülünce "e" gelmeli... Bu yüzden internetteki her metin, ek bir etiketleme emeği olmadan eğitim verisidir. LLM'leri mümkün kılan da bu: **kendi kendini denetleyen (self-supervised) öğrenme**.

## 1.4 Modelin "ne kadar yanlış" olduğunu ölçmek: cross-entropy

Model her konumda tüm sözlük üzerine bir olasılık dağılımı verir. Doğru token'a verdiği olasılık `p` ise kayıp:

```
kayıp = -ln(p)
```

- Model doğru cevaba %100 derse: `-ln(1) = 0` (mükemmel)
- %50 derse: `-ln(0.5) ≈ 0.69`
- %1 derse: `-ln(0.01) ≈ 4.6` (kötü)

Tüm konumların ortalaması **cross-entropy kaybı**dır. Eğitimin tek amacı bu sayıyı düşürmek.

**Önemli sağlama:** Eğitime başlamadan önce model rastgeledir ve her token'a yaklaşık eşit olasılık verir: `1/V`. O halde başlangıç kaybı `-ln(1/V) = ln(V)` civarında olmalı. GPT-2 için `ln(50257) ≈ 10.82`. İlk adımda kaybın çok farklı çıkması, kodda bir hata olduğunun en erken işaretidir. Bunu her eğitimde kontrol edeceğiz.

Bilgi notu: `e^kayıp` değerine **perplexity** denir; "model her adımda kaç seçenek arasında kararsız" diye okunabilir.

## 1.5 Logit, softmax, örnekleme

Model doğrudan olasılık üretmez; her token için sınırsız bir skor üretir (**logit**). Softmax bunları olasılığa çevirir:

```
p_i = e^(logit_i) / Σ e^(logit_j)
```

Metin üretirken bu dağılımdan **örnekleme** yaparız (her seferinde en yükseği seçmeyiz, yoksa metin tekrara düşer). Seçilen token girdiye eklenir ve döngü devam eder. Buna **otoregresif üretim** denir. ChatGPT'de cevabın kelime kelime akmasının sebebi budur.

## 1.6 Öğrenme: gradyan ve AdamW

1. **İleri geçiş:** Girdiyi modele ver, logitleri ve kaybı hesapla.
2. **Geri yayılım (`loss.backward()`):** PyTorch'un *autograd* motoru, kaybın her bir parametreye göre türevini (gradyanını) zincir kuralıyla otomatik hesaplar. Gradyan, "bu parametreyi biraz artırırsam kayıp ne kadar artar" sorusunun cevabıdır.
3. **Güncelleme (`opt.step()`):** Her parametreyi gradyanın tersi yönünde küçük bir adım (öğrenme oranı kadar) oynat.

Bunu milyonlarca kez tekrarlamak = eğitim. GPT-2 dahil tüm modeller **AdamW** kullanır; düz gradyan inişinin, her parametre için adım boyunu kendi ayarlayan gelişmiş bir sürümüdür. Detayı Ders 5'te.

## 1.7 En basit model: Bigram

Bigram modeli **sadece son token'a bakar**. Elinde V×V boyutunda bir tablo vardır: satır = şu anki token, sütun = sonraki token için skor. Eğitim, bu tablonun doğru sayılarla dolmasıdır. Aslında "hangi harften sonra hangi harf gelir" istatistiğini öğrenir.

`kod/ders01_bigram.py` dosyasındaki 5 adım, GPT-2'nin eğitim kodunun birebir iskeletidir:

| Adım | Bigram'da | GPT-2'de değişen |
|---|---|---|
| 1. Veri ve tokenizer | Karakter sözlüğü | BPE (50.257 token), 10 milyar token veri |
| 2. Batch | 32 × 8 karakter | 524.288 token/adım (gradyan biriktirme ile) |
| 3. Model | Tek bir tablo | 12 katmanlı Transformer, 124M parametre |
| 4. Eğitim döngüsü | AdamW, sabit lr | AdamW, warmup + kosinüs lr, bf16, gradyan kırpma |
| 5. Üretim | Aynı | Aynı |

Yani bundan sonraki her ders bu iskeletin bir parçasını büyütmekten ibaret.

### Çalıştır

```bash
# Örnek veri: Tiny Shakespeare (~1 MB)
curl -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python ders01_bigram.py input.txt
```

Ne görmelisin:
- Başlangıç kaybı ≈ `ln(65) ≈ 4.17`
- Eğitim sonunda ≈ 2.45–2.50 civarı
- Üretilen metin İngilizceye *benziyor* ama anlamsız: harf geçişleri doğru, kelimeler değil.

Neden daha iyisini yapamıyor? Çünkü sadece **bir önceki** karaktere bakıyor. "th" gördükten sonra "e" gelme ihtimalinin yüksek olduğunu bilemez; sadece "h"yi görür. **Bağlamı kullanmak** gerekiyor, işte self-attention (Ders 3) tam olarak bunu çözüyor.

## 1.8 GPT-2 124M'ye bakış: 124 milyon sayı nerede?

| Parça | Hesap | Parametre |
|---|---|---|
| Token gömme (`wte`) | 50.257 × 768 | 38.597.376 |
| Pozisyon gömme (`wpe`) | 1.024 × 768 | 786.432 |
| 12 × Transformer bloğu | 12 × 7.087.872 | 85.054.464 |
| Son LayerNorm | 2 × 768 | 1.536 |
| Çıkış katmanı | `wte` ile paylaşımlı (weight tying) | 0 |
| **Toplam** | | **124.439.808** |

Dikkat çekici nokta: parametrelerin üçte biri sadece token tablosunda. Ders 4'te bu tabloyu satır satır hesaplayıp kendi `model.py`'mızla doğrulayacağız.

## 1.9 Senin laptopun için ön hesap

Eğitimin hesap maliyeti kabaca **6 × parametre × token** FLOP:

```
6 × 124M × 10 milyar token ≈ 7.4 × 10^18 FLOP
```

Bizim donanım: **RTX 4050 Laptop, 6 GB VRAM**. Bu kart bf16 ile gerçekçi olarak saniyede ~8–12 TFLOP (≈10^13) verim çıkarır (kesin sayıyı Ders 8'de kendi ölçümümüzle bulacağız) → 10 milyar token **~8–10 gün**. Bu yüzden planımız:

1. Ders 1–4: Küçük modeller, küçük veri; laptop fazlasıyla yeterli.
2. İlk tam GPT-2 koşusu: ~1 milyar token ile (laptopta ~1 gün, gece boyu çalıştırılabilir). Model akıcıya yakın İngilizce üretir.
3. Tam 10 milyar token: ihtiyaç olursa birkaç saatlik bulut GPU kiralaması (~20–30 $).

Bellek: 124M parametre için ağırlık + gradyan + AdamW durumu ≈ 2 GB. Kalan ~4 GB aktivasyonlara kalır; 6 GB'a sığmak için mikro-batch küçük tutulur (ör. 4–8 × 1024 token) ve GPT-2'nin 0,5M token'lık batch'i **gradyan biriktirme** ile taklit edilir (Ders 5).

## Ödevler

1. `ders01_bigram.py`'yi Tiny Shakespeare ile çalıştır; başlangıç kaybının `ln(65)`'e yakın olduğunu doğrula.
2. `lr` değerini `1e-1` ve `1e-4` yap. Kayıp eğrisi nasıl değişiyor? Neden?
3. Eğitim bitince `model.table.weight`'ten "q" harfinin satırını al, softmax uygula. En olası sonraki harf ne? (İpucu: İngilizcede q'dan sonra neredeyse hep aynı harf gelir.)
4. Düşünce sorusu: Doğrulama (val) kaybı neden eğitim kaybından çok farklı değil? Hangi durumda farklılaşırdı?

**Sonraki ders:** Tokenizer. Karakter yerine GPT-2'nin kullandığı BPE'yi sıfırdan yazacağız ve Türkçenin neden "pahalı" olduğunu göreceğiz.
