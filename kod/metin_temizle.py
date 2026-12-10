r"""PDF'ten cikarilmis metni egitime hazir hale getirir.
Kullanim (PowerShell): python kod\metin_temizle.py girdi.txt cikti.txt
Yaptiklari:
  - Satir sonlarini duzeltir (Windows CRLF -> LF)
  - Sadece sayidan olusan satirlari (sayfa numaralari) siler
  - PDF'in sayfa genisligi yuzunden bolunmus satirlari tekrar birlestirir
  - Bos satirlari ve fazla bosluklari temizler
"""
import re
import sys

girdi, cikti = sys.argv[1], sys.argv[2]
metin = open(girdi, encoding="utf-8").read().replace("\r\n", "\n").replace("\r", "\n")

satirlar = []
for s in metin.split("\n"):
    s = re.sub(r"[ \t]+", " ", s).strip()
    if not s or s.isdigit():           # bos satir veya sayfa numarasi
        continue
    satirlar.append(s)

paragraflar, parca = [], []
for s in satirlar:
    parca.append(s)
    baslik = s.isupper() and len(s) < 120               # BUYUK HARFLI baslik
    if baslik or s.endswith((".", "!", "?", ":", "...", "…", '"', "»")):
        paragraflar.append(" ".join(parca))
        parca = []
if parca:
    paragraflar.append(" ".join(parca))

sonuc = "\n".join(paragraflar) + "\n"
open(cikti, "w", encoding="utf-8").write(sonuc)
print(f"{len(metin):,} karakter -> {len(sonuc):,} karakter, {len(paragraflar):,} paragraf")
print(f"farkli karakter sayisi (sozluk): {len(set(sonuc))}")
