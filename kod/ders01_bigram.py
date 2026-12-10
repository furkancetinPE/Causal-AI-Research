"""Ders 1: Bigram dil modeli.
Kullanim: python ders01_bigram.py input.txt
Model, bir karakterden sonra hangi karakterin gelecegini tahmin etmeyi ogrenir.
"""
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1) Veri: metni oku, karakter sozlugu kur
text = open(sys.argv[1], encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}      # karakter -> sayi
itos = {i: c for c, i in stoi.items()}          # sayi -> karakter
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
print(f"metin uzunlugu: {len(text):,} karakter, sozluk: {vocab_size} token, cihaz: {device}")

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

# 2) Rastgele parcalar (batch) al: x girdi, y bir adim kaydirilmis hedef
block_size, batch_size = 8, 32
def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

# 3) Model: her token icin sonraki tokenin skorlarini (logit) tutan bir tablo
class BigramLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)                     # (B, T, V)
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            probs = F.softmax(logits[:, -1, :], dim=-1)   # son konumun olasiliklari
            nxt = torch.multinomial(probs, num_samples=1)  # olasiliga gore ornekle
            idx = torch.cat([idx, nxt], dim=1)
        return idx

model = BigramLM(vocab_size).to(device)

@torch.no_grad()
def estimate_loss(iters=50):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.stack([model(*get_batch(split))[1] for _ in range(iters)])
        out[split] = losses.mean().item()
    model.train()
    return out

import math
print(f"egitim oncesi beklenen kayip ~ ln({vocab_size}) = {math.log(vocab_size):.3f}")
print("egitim oncesi:", estimate_loss())

# 4) Egitim dongusu
opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
for step in range(3001):
    x, y = get_batch("train")
    _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()        # autograd: kaybin her parametreye gore turevi
    opt.step()             # parametreleri turevin tersi yonunde guncelle
    if step % 500 == 0:
        print(f"adim {step:5d}  {estimate_loss()}")

# 5) Uretim
start = torch.zeros((1, 1), dtype=torch.long, device=device)
print("\n--- uretilen metin ---")
print(decode(model.generate(start, 300)[0].tolist()))
