# Kurulum (Windows + Antigravity terminali = PowerShell)

Antigravity'deki terminal **PowerShell**'dir (satır başında `PS C:\...>` yazar). Bu repodaki tüm komutlar PowerShell içindir.

Bir satırı yazıp Enter'a basın, bitmesini bekleyin (imleç tekrar `PS ...>` satırına dönünce bitmiştir), sonra sıradakine geçin.

## A. Bir kez yapılacaklar

### 1. Klasörü Masaüstüne taşı
```powershell
cd $HOME\Desktop
Move-Item "$HOME\Desktop\Compare Infrastructure\colossal" "$HOME\Desktop\colossal"
```

### 2. Antigravity'de klasörü aç
File → Open Folder → `Masaüstü\colossal`. Terminal artık bu klasörde açılır.

### 3. Conda'yı PowerShell'e tanıt
```powershell
Test-Path "$HOME\anaconda3\Scripts\conda.exe"
& "$HOME\anaconda3\Scripts\conda.exe" init powershell
```
İlk satır `True` yazmalı. Sonra **terminali kapatıp yenisini açın** (çöp kutusu simgesi, ardından Terminal → New Terminal).

Yeni terminalde satır başında `(base)` görmelisiniz. Kontrol:
```powershell
conda --version
```

Kırmızı "running scripts is disabled on this system" hatası çıkarsa:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
`Y` yazıp Enter, terminali kapatıp yeniden açın.

### 4. Proje ortamını kur
```powershell
conda create -n colossal python=3.11 -y
conda activate colossal
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy tiktoken
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Son satır `True NVIDIA GeForce RTX 4050 Laptop GPU` yazmalı.

### 5. Veriyi indir ve ilk modeli çalıştır
```powershell
curl.exe -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python kod\ders01_bigram.py input.txt
```

## B. Her çalışmaya başlarken
Antigravity'de `colossal` klasörünü açın, yeni terminalde:
```powershell
conda activate colossal
```
Satır başında `(colossal)` görüyorsanız hazırsınız.
