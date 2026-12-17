"""Gözler: CSV / Excel okuma ve temel kontroller."""
from pathlib import Path

import pandas as pd


def veri_oku(yol: str | Path, sayfa: str | int = 0) -> pd.DataFrame:
    """CSV veya Excel dosyasını okur, sayısal olmayan ve eksik sütunları raporlar."""
    yol = Path(yol)
    if yol.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(yol, sheet_name=sayfa)
    else:
        df = pd.read_csv(yol)

    eksik = df.columns[df.isna().any()].tolist()
    if eksik:
        print(f"[veri] Eksik değer içeren sütunlar: {eksik}. Bu satırlar atılıyor.")
        df = df.dropna()

    sayisal_degil = df.select_dtypes(exclude="number").columns.tolist()
    if sayisal_degil:
        print(f"[veri] Sayısal olmayan sütunlar 0/1 kodlanıyor: {sayisal_degil}")
        df = pd.get_dummies(df, columns=sayisal_degil, drop_first=True, dtype=float)

    return df
