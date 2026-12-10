# Colossal: Sıfırdan GPT-2 (124M) Müfredatı

Yöntem: her derste önce kavram, sonra o kavramı kendi elimizle kodlayan küçük bir parça. Dersler bittiğinde parçalar birleşip tam bir GPT-2 eğitim kodu oluşturur.

| # | Ders | Ne öğreniyoruz | Ne üretiyoruz |
|---|------|----------------|---------------|
| 0 | Ortam kurulumu | Python, PyTorch, CUDA, WSL2 | Çalışan `torch.cuda.is_available()` |
| 1 | Dil modeli nedir? | Token, olasılık, sonraki token tahmini, cross-entropy kaybı | Bigram modeli (PyTorch) |
| 2 | Tokenizer | Karakter vs. kelime vs. BPE; GPT-2'nin 50.257 tokenlık sözlüğü | Mini BPE tokenizer |
| 3 | Self-attention | Query/Key/Value, maskeleme, çok başlı dikkat | Attention bloğu |
| 4 | Transformer ve GPT-2 mimarisi | LayerNorm, MLP, residual, pozisyon gömmeleri; 124M parametrenin hesabı | `model.py` |
| 5 | Eğitim döngüsü | AdamW, öğrenme oranı planı, gradyan biriktirme, karma hassasiyet (bf16) | `train.py` |
| 6 | Veri | FineWeb-Edu, tokenize edip parçalara (shard) bölme | `prepare_data.py` |
| 7 | Değerlendirme | Doğrulama kaybı, HellaSwag, örnek üretim | `eval.py` |
| 8 | Verimlilik | Flash attention, `torch.compile`, MFU, bellek hesabı | Hızlandırılmış eğitim |
| 9 | Ölçek: "Colossal" tarafı | DDP, FSDP, ZeRO, Colossal-AI, tensör/pipeline paralelliği | Çok GPU'lu eğitim |

Sonraki faz: Türkçe tokenizer ve model, ardından CTAI yönünde dikey (finans/ülke riski) model.
