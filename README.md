# Colossal

Sıfırdan, saf PyTorch ile kendi GPT-2 (124M) modelimizi yazıp eğitiyoruz; sonra bunu çok GPU'lu dağıtık eğitime (Colossal-AI / FSDP) ve nedensel + topolojik yapay zekâ (CTAI) yönüne taşıyacağız.

Yöntem: **üreterek öğrenmek.** Her ders bir kavramı anlatır ve o kavramı kodlayan küçük bir parça üretir; parçalar birleşince tam bir GPT-2 eğitim kodu ortaya çıkar.

## İçerik

- [Müfredat](dersler/00-mufredat.md)
- [Ders 1: Dil modeli nedir?](dersler/01-dil-modeli-nedir.md) · kod: [`kod/ders01_bigram.py`](kod/ders01_bigram.py)
- [Nedensel motor](causal/README.md): keşif, çıkarım, çürütme (CPU, DoWhy + causal-learn)

## Veri

- `veri/shakespeare.txt`: Tiny Shakespeare (~1,1 MB, İngilizce, telifsiz)
- `veri/nutuk.txt`: Nutuk'un sadeleştirilmiş baskısı (~1,5 MB, Türkçe). Baskının telif durumu net olmadığı için repoya konmuyor; yerelde tutulur.
- Kendi metninizi eklemek için: `python kod\metin_temizle.py ham.txt veri\yeni.txt`

Hangi metinle eğitileceği komutun sonundaki dosya adıyla seçilir:
`python kod\ders01_bigram.py veri\nutuk.txt`

## Donanım

Başlangıç: tek bir RTX 4050 Laptop GPU (6 GB VRAM). Tam 10 milyar token'lık eğitim gerekirse kısa süreli bulut GPU.

## Kurulum

Windows (Antigravity / PowerShell) için adım adım rehber: [dersler/kurulum-windows.md](dersler/kurulum-windows.md)

Linux / WSL2:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Hedef metrikler (GPT-2 124M)

| Metrik | OpenAI GPT-2 124M | Bizim hedef |
|---|---|---|
| HellaSwag (4 seçenekli) | ~%29,5 | ≥ %29,5 |
| Başlangıç kaybı | ln(50257) ≈ 10,82 | sağlama kontrolü |
